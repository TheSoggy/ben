import faulthandler
faulthandler.enable()
from gevent import monkey
monkey.patch_all()
import copy
import gc
import os
import sys
import platform
import ctypes
import gevent
os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = 'T'
# Just disables the warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ["GRPC_VERBOSITY"] = "ERROR"
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["ABSL_MIN_LOG_LEVEL"] = "2"
import logging
import traceback
import util
# Intil fixed in Keras, this is needed to remove a wrong warning
import warnings
warnings.filterwarnings("ignore")

# Set logging level to suppress warnings
logging.getLogger().setLevel(logging.ERROR)

# Configure absl logging to suppress TensorFlow/Abseil logs when installed
try:
    import absl.logging
    absl.logging.get_absl_handler().python_handler.stream = open(os.devnull, 'w')
    absl.logging.set_verbosity(absl.logging.FATAL)
    absl.logging.set_stderrthreshold(absl.logging.FATAL)
except ImportError:
    pass

import psutil

from gevent.pywsgi import WSGIServer
import datetime 
import time

from botbidder import BotBid
from botopeninglead import BotLead
from botcardplayer import CardPlayer
from bidding import bidding
from objects import Card, CardResp
import deck52
import binary

# Import PIMC exceptions for fallback handling
try:
    from pimc.PIMC import PIMCNoPlayoutError as PIMCNoPlayoutErrorDeclarer
except ImportError:
    PIMCNoPlayoutErrorDeclarer = None
try:
    from pimc.PIMCDef import PIMCNoPlayoutError as PIMCNoPlayoutErrorDefender
except ImportError:
    PIMCNoPlayoutErrorDefender = None

# Import ACE classes for alternative play engine
try:
    from ace.ACE import ACEDLL
except ImportError:
    ACEDLL = None
try:
    from ace.ACEDef import ACEDefDLL
except ImportError:
    ACEDefDLL = None

from flask import Flask, Response, request, jsonify, abort
from flask_cors import CORS
from werkzeug.exceptions import HTTPException
import json
import logging
from logging.handlers import TimedRotatingFileHandler
from collections import OrderedDict
from threading import BoundedSemaphore, Lock
from os_lock import new_os_lock

_BBA_PLAY_FEATURES_CACHE = OrderedDict()
_BBA_PLAY_FEATURES_CACHE_MAX = 512
_BBA_PLAY_FEATURES_LOCK = new_os_lock()

# Offload heavy CPU compute (/lead, /play, /claim) to gevent's native OS
# threadpool while holding the cooperative gevent `model_lock_play` on the
# greenlet. Because BridgeSolver (ctypes) and ONNX Runtime (C++) release the
# GIL, running them in a threadpool thread frees the worker's gevent event loop
# so fast /bid (~1.4 ms), /explain (~0.5 ms), /health and /metrics requests
# are served immediately instead of head-of-line blocking behind /lead or /play.
_OFFLOAD_PLAY = os.environ.get("BEN_OFFLOAD_PLAY", "1").strip().lower() not in ("0", "false", "no")


def _run_in_threadpool(fn, *args, **kwargs):
    """Run CPU-bound compute in gevent's OS threadpool when offloading is enabled."""
    if _OFFLOAD_PLAY:
        return gevent.get_hub().threadpool.apply(fn, args, kwargs)
    return fn(*args, **kwargs)


def request_models(tournament_arg=None):
    """Return a shallow per-request copy of `models` with `matchpoint` set.

    Matches upstream v0.9.0.10's per-request model isolation so concurrent IMP
    and MP requests (or /explain calls) can never mutate or corrupt another
    in-flight request's scoring mode.
    """
    req_models = copy.copy(models)
    if tournament_arg:
        req_models.matchpoint = tournament_arg.lower() == "mp"
    return req_models


def _get_bba_play_features(our_cc, their_cc, position_i, vuln, dealer_i, mp, auction, effective_verbose):
    """Cached BBA aceking + auction explanation for /play (constant across all 52 cards of a deal)."""
    key = (our_cc, their_cc, position_i, bool(vuln[0]), bool(vuln[1]), dealer_i, bool(mp), tuple(auction))
    if not effective_verbose:
        with _BBA_PLAY_FEATURES_LOCK:
            cached = _BBA_PLAY_FEATURES_CACHE.get(key)
            if cached is not None:
                _BBA_PLAY_FEATURES_CACHE.move_to_end(key)
                aceking, explanation, preempted = cached
                return dict(aceking), list(explanation), preempted

    from bba.BBA import BBABotBid
    bba_bot = BBABotBid(our_cc, their_cc, position_i, "KJ53.KJ7.AT92.K5", vuln, dealer_i, mp, effective_verbose)
    aceking = bba_bot.find_aces(auction)
    explanation, _, preempted = bba_bot.explain_auction(auction)

    if not effective_verbose:
        with _BBA_PLAY_FEATURES_LOCK:
            _BBA_PLAY_FEATURES_CACHE[key] = (dict(aceking), list(explanation), preempted)
            _BBA_PLAY_FEATURES_CACHE.move_to_end(key)
            while len(_BBA_PLAY_FEATURES_CACHE) > _BBA_PLAY_FEATURES_CACHE_MAX:
                _BBA_PLAY_FEATURES_CACHE.popitem(last=False)

    return aceking, explanation, preempted

import health
from observability import BEN_PLAY_PHASE, lock_timed, phase_timed
from nn.timing import ModelTimer

# Intil fixed in Keras, this is needed to remove a wrong warning
import warnings
warnings.filterwarnings("ignore")

# Set logging level to suppress warnings
logging.getLogger().setLevel(logging.CRITICAL)
from nn.opponents import Opponents

from flask_limiter import Limiter
from flask_limiter.util import get_remote_address # Default key function (limits by IP)

import pprint
import argparse
import conf
from ddsolver.ddsrecorder import DDSRecorder
import numpy as np
from sample import Sample
from util import get_play_status, get_singleton, get_possible_cards, calculate_seed
from claim import Claimer

dealer_enum = {'N': 0, 'E': 1, 'S': 2, 'W': 3}
from colorama import Fore, Back, Style, init

version = '0.8.7.7'
init()

def handle_exception(e):
    sys.stderr.write(f"{str(e)}\n")
    traceback_str = traceback.format_exception(type(e), e, e.__traceback__)
    traceback_lines = "".join(traceback_str).splitlines()
    file_traceback = []
    for line in reversed(traceback_lines):
        if line.startswith("  File"):
            file_traceback.append(line.strip()) 
    if file_traceback:
        sys.stderr.write(f"{Fore.RED}")
        sys.stderr.write('\n'.join(file_traceback)+'\n')
        sys.stderr.write(f"{Fore.RESET}")

def get_execution_path():
    # Get the directory where the program is started from either PyInstaller executable or the script
    return os.getcwd()


def _record_phase(phase, elapsed, timings, emit_prometheus=True):
    """Record a single phase observation to the histogram and (optionally) a per-request dict."""
    if emit_prometheus:
        BEN_PLAY_PHASE.labels(phase=phase).observe(elapsed)
    if timings is not None:
        timings[phase] = timings.get(phase, 0.0) + elapsed


def play_api(dealer_i, vuln_ns, vuln_ew, hands, models, sampler, contract, strain_i, decl_i, auction, play, cardplayer_i, claim, features, verbose, timings=None, emit_prometheus=True):
    # `timings` is an optional dict — when provided, per-phase elapsed
    # seconds are accumulated under fixed keys (engine_init,
    # card_player_init, sampling, play_card) so the caller can log a
    # single structured line per request. Phase histograms are emitted
    # unconditionally to Prometheus regardless.
    level = int(contract[0])
    is_decl_vuln = [vuln_ns, vuln_ew, vuln_ns, vuln_ew][decl_i]

    lefty_hand_str = hands[(decl_i + 1) % 4]
    dummy_hand_str = hands[(decl_i + 2) % 4]
    righty_hand_str = hands[(decl_i + 3) % 4]
    decl_hand_str = hands[decl_i]

    pimc = [None, None, None, None]

    # Check if engines are enabled (ACE > PIMC priority)
    ace_use_declaring = getattr(models, 'ace_use_declaring', False)
    ace_use_defending = getattr(models, 'ace_use_defending', False)

    # We should only instantiate the play engine for the position we are playing
    _phase_t0 = time.monotonic()
    if ace_use_declaring and cardplayer_i == 3 and ACEDLL is not None:
        declarer = ACEDLL(models, dummy_hand_str, decl_hand_str, contract, is_decl_vuln, sampler, verbose)
        pimc[1] = declarer
        pimc[3] = declarer
        if verbose:
            print("ACE", dummy_hand_str, decl_hand_str, contract)
    elif models.pimc_use_declaring and cardplayer_i == 3:
        from pimc.PIMC import BGADLL
        declarer = BGADLL(models, dummy_hand_str, decl_hand_str, contract, is_decl_vuln, sampler, verbose)
        pimc[1] = declarer
        pimc[3] = declarer
        if verbose:
            print("PIMC", dummy_hand_str, decl_hand_str, contract)
    else:
        pimc[1] = None
        pimc[3] = None

    if ace_use_defending and (cardplayer_i == 0) and ACEDefDLL is not None:
        pimc[0] = ACEDefDLL(models, dummy_hand_str, lefty_hand_str, contract, is_decl_vuln, 0, sampler, verbose)
        if verbose:
            print("ACE", dummy_hand_str, lefty_hand_str, righty_hand_str, contract)
    elif models.pimc_use_defending and (cardplayer_i == 0):
        from pimc.PIMCDef import BGADefDLL
        pimc[0] = BGADefDLL(models, dummy_hand_str, lefty_hand_str, contract, is_decl_vuln, 0, sampler, verbose)
        if verbose:
            print("PIMC", dummy_hand_str, lefty_hand_str, righty_hand_str, contract)
    else:
        pimc[0] = None

    if ace_use_defending and (cardplayer_i == 2) and ACEDefDLL is not None:
        pimc[2] = ACEDefDLL(models, dummy_hand_str, righty_hand_str, contract, is_decl_vuln, 2, sampler, verbose)
        if verbose:
            print("ACE", dummy_hand_str, lefty_hand_str, righty_hand_str, contract)
    elif models.pimc_use_defending and (cardplayer_i == 2):
        from pimc.PIMCDef import BGADefDLL
        pimc[2] = BGADefDLL(models, dummy_hand_str, righty_hand_str, contract, is_decl_vuln, 2, sampler, verbose)
        if verbose:
            print("PIMC", dummy_hand_str, lefty_hand_str, righty_hand_str, contract)
    else:
        pimc[2] = None
    _record_phase("engine_init", time.monotonic() - _phase_t0, timings, emit_prometheus)

    _phase_t0 = time.monotonic()
    card_players = [
        CardPlayer(models, 0, lefty_hand_str, dummy_hand_str, contract, is_decl_vuln, sampler, pimc[0], dds, verbose, auction=auction, dealer_i=dealer_i, decl_i=decl_i),
        CardPlayer(models, 1, dummy_hand_str, decl_hand_str, contract, is_decl_vuln, sampler, pimc[1], dds, verbose, auction=auction, dealer_i=dealer_i, decl_i=decl_i),
        CardPlayer(models, 2, righty_hand_str, dummy_hand_str, contract, is_decl_vuln, sampler, pimc[2], dds, verbose, auction=auction, dealer_i=dealer_i, decl_i=decl_i),
        CardPlayer(models, 3, decl_hand_str, dummy_hand_str, contract, is_decl_vuln, sampler, pimc[3], dds, verbose, auction=auction, dealer_i=dealer_i, decl_i=decl_i)
    ]
    _record_phase("card_player_init", time.monotonic() - _phase_t0, timings, emit_prometheus)

    # Clear sample cache at start of new hand
    sampler.clear_sample_cache()

    player_cards_played = [[] for _ in range(4)]
    player_cards_played52 = [[] for _ in range(4)]
    shown_out_suits = [set() for _ in range(4)]
    discards = [set() for _ in range(4)]

    leader_i = 0

    tricks = []
    tricks52 = []
    trick_won_by = []

    opening_lead52 = Card.from_symbol(play[0]).code()
    opening_lead = deck52.card52to32(opening_lead52)

    current_trick = [opening_lead]
    current_trick52 = [opening_lead52]

    card_players[0].hand52[opening_lead52] -= 1
    card_i = 0
    deck = x = np.ones((52))
    for trick_i in range(13):
        if trick_i != 0 and verbose:
            print(f"trick {trick_i+1} lead:{leader_i}")

        for player_i in map(lambda x: x % 4, range(leader_i, leader_i + 4)):
            if verbose:
                print('player {}'.format(player_i))
            
            if trick_i == 0 and player_i == 0:
                # To get the state right we ask for the play when using Tf.2X
                if verbose:
                    print('skipping opening lead for ',player_i)
                deck[opening_lead52] -= 1
                for i, card_player in enumerate(card_players):
                    card_player.set_real_card_played(opening_lead52, player_i)
                    card_player.set_card_played(trick_i=trick_i, leader_i=leader_i, i=0, card=opening_lead)
                continue

            card_i += 1
            if card_i >= len(play):
                if claim:
                    claimer = Claimer(verbose, dds)
                    for i in range(52):
                        if deck[i] != 0: 
                            for j in range(4):
                                if card_players[j].hand52[i] != 0:
                                  deck[i] -= 1  
                    #We need to find the missing cards and distribute between the 2 hidden hands
                    canclaim = claimer.claimapi(
                        strain_i=strain_i,
                        player_i=player_i,
                        hands52=[card_player.hand52 for card_player in card_players],
                        n_samples=1,
                        hidden_cards=deck,
                        current_trick=current_trick52
                    )
                    claimedbydeclarer = (player_i == 3) or (player_i == 1)
                    if (claim <= canclaim):
                        # player_i is relative to declarer
                        if claimedbydeclarer:
                            msg = f"Contract: {contract} Accepted declarers claim of {claim} tricks"
                        else:
                            msg = f"Contract: {contract} Accepted opponents claim of {claim} tricks"
                    else:
                        if claimedbydeclarer:
                            msg = f"Declarer claimed {claim} tricks - rejected {canclaim}"
                        else:
                            msg = f"Opponents claimed {claim} tricks - rejected {canclaim}"
                    print(msg)
                    return None, player_i, msg

                assert (player_i == cardplayer_i or (player_i == 1 and cardplayer_i == 3)), f"Cardplay order is not correct {play} {player_i} {cardplayer_i} (or another player to play a card)"
                play_status = get_play_status(card_players[player_i].hand52,current_trick52, strain_i)
                if verbose:
                    print("play_status", play_status)

                if play_status == "Forced" and models.autoplaysingleton:
                    card = get_singleton(card_players[player_i].hand52,current_trick52)
                    card_resp = CardResp(
                        card=Card.from_code(card),
                        candidates=[],
                        samples=[],
                        shape=-1,
                        hcp=-1, 
                        quality=None,
                        who="Forced",
                        claim = -1
                    )
                    return card_resp, player_i, play_status
                # if play status = follow 
                # and all out cards are equal value (like JT9)
                # the play lowest if defending and highest if declaring
                # and a possible trick
                # Perhaps we should make it random
                if play_status == "Follow":
                    high, low = get_possible_cards(card_players[player_i].hand52,current_trick52)
                    if high != -1:
                        if player_i == 3: 
                            card = high 
                        else: 
                            card = low
                        card_resp = CardResp(
                            card=Card.from_code(card),
                            candidates=[],
                            samples=[],
                            shape=-1,
                            hcp=-1,
                            quality=None,
                            who="Follow", 
                            claim = -1
                        )                        
                        return card_resp, player_i, play_status
                played_cards = [card for row in player_cards_played52 for card in row] + current_trick52
                # No obvious play, so we roll out
                _phase_t0 = time.monotonic()
                rollout_states, bidding_scores, c_hcp, c_shp, quality, probability_of_occurence, lead_scores, play_scores, logical_play_scores, discard_scores, worlds = sampler.init_rollout_states(trick_i, player_i, card_players, played_cards, player_cards_played, shown_out_suits, discards, features["aceking"], current_trick, opening_lead52, auction, card_players[player_i].hand_str, card_players[player_i].public_hand_str, [vuln_ns, vuln_ew], models, card_players[player_i].get_random_generator())
                _record_phase("sampling", time.monotonic() - _phase_t0, timings, emit_prometheus)
                assert rollout_states[0].shape[0] > 0, "No samples for DDSolver"

                card_players[player_i].check_pimc_constraints(trick_i, rollout_states, quality)

                _phase_t0 = time.monotonic()
                card_resp =  card_players[player_i].play_card(trick_i, leader_i, current_trick52, tricks52, rollout_states, worlds, bidding_scores, quality, probability_of_occurence, shown_out_suits, play_status, lead_scores, play_scores, logical_play_scores, discard_scores, features)
                _record_phase("play_card", time.monotonic() - _phase_t0, timings, emit_prometheus)

                card_resp.hcp = c_hcp
                card_resp.shape = c_shp
                if verbose:
                    print(f"{Fore.LIGHTCYAN_EX}")
                    pprint.pprint(card_resp.to_dict(), width=200)
                    print(f"{Fore.RESET}")
            
                return card_resp, player_i, "Calculated"

            card52 = Card.from_symbol(play[card_i]).code()
            # print(play[card_i], card52, card_i, player_i, cardplayer_i)
            deck[card52] -= 1
            card32 = deck52.card52to32(card52)

            for card_player in card_players:
                card_player.set_real_card_played(card52, player_i)
                card_player.set_card_played(trick_i=trick_i, leader_i=leader_i, i=player_i, card=card32)

            current_trick.append(card32)

            current_trick52.append(card52)

            card_players[player_i].set_own_card_played52(card52)
            if player_i == 1:
                for i in [0, 2, 3]:
                    card_players[i].set_public_card_played52(card52)
            if player_i == 3:
                card_players[1].set_public_card_played52(card52)

            # update shown out state
            if card32 // 8 != current_trick[0] // 8:  # card is different suit than lead card
                shown_out_suits[player_i].add(current_trick[0] // 8)
                discards[player_i].add((trick_i,card32))

        # sanity checks after trick completed
        assert len(current_trick) == 4

        # for i in [cardplayer_i] + ([1] if cardplayer_i == 3 else []):
        #     if cardplayer_i == 1:
        #         break
        #     assert np.min(card_player.hand52) == 0, card_player.hand52
        #     assert np.min(card_player.public52) == 0
        #     assert np.sum(card_player.hand52) == 13 - trick_i - 1
        #     assert np.sum(card_player.public52) == 13 - trick_i - 1

        tricks.append(current_trick)
        tricks52.append(current_trick52)

        if models.pimc_use_declaring or models.pimc_use_defending or ace_use_declaring or ace_use_defending:
            for card_player in card_players:
                if isinstance(card_player, CardPlayer) and card_player.pimc:
                    card_player.pimc.reset_trick()

        # initializing for the next trick
        # initialize hands
        for i, card32 in enumerate(current_trick):
            card_players[(leader_i + i) % 4].x_play[:, trick_i + 1, 0:32] = card_players[(leader_i + i) % 4].x_play[:, trick_i, 0:32]
            card_players[(leader_i + i) % 4].x_play[:, trick_i + 1, 0 + card32] -= 1

        # initialize public hands
        for i in (0, 2, 3):
            card_players[i].x_play[:, trick_i + 1, 32:64] = card_players[1].x_play[:, trick_i + 1, 0:32]
        card_players[1].x_play[:, trick_i + 1, 32:64] = card_players[3].x_play[:, trick_i + 1, 0:32]

        for card_player in card_players:
            # initialize last trick
            for i, card32 in enumerate(current_trick):
                card_player.x_play[:, trick_i + 1, 64 + i * 32 + card32] = 1
                
            # initialize last trick leader
            card_player.x_play[:, trick_i + 1, 288 + leader_i] = 1

            # initialize level
            card_player.x_play[:, trick_i + 1, 292] = level

            # initialize strain
            card_player.x_play[:, trick_i + 1, 293 + strain_i] = 1

        # sanity checks for next trick
        # for i in [cardplayer_i] + ([1] if cardplayer_i == 3 else []):
        #     if cardplayer_i == 1:
        #         break
        #     assert np.min(card_player.x_play[:, trick_i + 1, 0:32]) == 0
        #     assert np.min(card_player.x_play[:, trick_i + 1, 32:64]) == 0
        #     assert np.sum(card_player.x_play[:, trick_i + 1, 0:32], axis=1) == 13 - trick_i - 1
        #     assert np.sum(card_player.x_play[:, trick_i + 1, 32:64], axis=1) == 13 - trick_i - 1

        trick_winner = (leader_i + deck52.get_trick_winner_i(current_trick52, (strain_i - 1) % 5)) % 4
        trick_won_by.append(trick_winner)


        if trick_winner % 2 == 0:
            card_players[0].n_tricks_taken += 1
            card_players[2].n_tricks_taken += 1
            if models.pimc_use_defending or ace_use_defending:
                if isinstance(card_players[0], CardPlayer) and card_players[0].pimc:
                    card_players[0].pimc.update_trick_needed()
                if isinstance(card_players[2], CardPlayer) and card_players[2].pimc:
                    card_players[2].pimc.update_trick_needed()
        else:
            card_players[1].n_tricks_taken += 1
            card_players[3].n_tricks_taken += 1
            if models.pimc_use_declaring or ace_use_declaring:
                if isinstance(card_players[3], CardPlayer) and card_players[3].pimc:
                    card_players[3].pimc.update_trick_needed()

        if verbose:
            print('trick52 {} cards={}. won by {}'.format(trick_i+1, list(map(deck52.decode_card, current_trick52)), trick_winner))

        # update cards shown
        for i, card32 in enumerate(current_trick):
            player_cards_played[(leader_i + i) % 4].append(card32)
        
        for i, card in enumerate(current_trick52):
            player_cards_played52[(leader_i + i) % 4].append(card)

        leader_i = trick_winner
        current_trick = []
        current_trick52 = []

# Custom function to convert string to boolean
def str_to_bool(value):
    if value.lower() in ['true', '1', 't', 'y', 'yes']:
        return True
    elif value.lower() in ['false', '0', 'f', 'n', 'no']:
        return False
    raise ValueError("Invalid boolean value")


def create_auction(bids, dealer_i):
    # Convert various bid notations to standard format:
    # '--' or 'P' -> 'PASS', 'DB' or 'X' -> 'X', 'RD' or 'XX' -> 'XX'
    def normalize_bid(bid):
        b = bid.upper()
        if b == 'P' or b == '--':
            return 'PASS'
        if b == 'DB':
            return 'X'
        if b == 'RD':
            return 'XX'
        return b
    auction = [normalize_bid(bid) for bid in bids]
    auction = ['PAD_START'] * dealer_i + auction
    return auction

def parse_ctx_to_bids(ctx):
    """
    Parse the ctx (auction context) parameter into a list of bids.

    Accepts multiple formats:
    - New dash-separated: "P-1S-P-3N-P-4S-P-P-P" (single dashes between bids)
    - Old 2-char format: "P 1SP 3NP 4SP P P " or "--1N--3N------" (where -- = Pass)

    Returns a list of bid strings.
    """
    if not ctx:
        return []

    # Detect format: if contains '--' (double dash = Pass in old format), use 2-char chunking
    # New format uses single dashes to separate bids like "P-1N-P-3N"
    # Old format uses '--' for Pass: "--1N--3N--" means "Pass, 1N, Pass, 3N, Pass"

    if '--' in ctx:
        # Old format with '--' for Pass - use 2-char chunking
        ctx_clean = ctx.replace(' ', '')
        bids = [ctx_clean[i:i+2] for i in range(0, len(ctx_clean), 2)]
    elif '-' in ctx:
        # New dash-separated format: "P-1N-P-3N-P-P-P"
        bids = [b.strip() for b in ctx.split('-') if b.strip()]
    elif ' ' in ctx and len(ctx.split()) > 1:
        # Could be space-separated individual bids or the old format
        parts = ctx.split()
        # If parts look like individual bids (1-2 chars each), treat as space-separated
        if all(len(p) <= 2 for p in parts):
            bids = parts
        else:
            # Fall back to 2-char chunking
            ctx_clean = ctx.replace(' ', '')
            bids = [ctx_clean[i:i+2] for i in range(0, len(ctx_clean), 2)]
    else:
        # Concatenated format - split into 2-character chunks
        bids = [ctx[i:i+2] for i in range(0, len(ctx), 2)]

    return bids

def parse_vuln(v):
    """
    Parse vulnerability from absolute format to [vuln_ns, vuln_ew].

    Accepted formats:
    - None, - (empty): No one vulnerable
    - NS, N-S: North-South vulnerable
    - EW, E-W: East-West vulnerable
    - All, Both: Both sides vulnerable

    Returns: [vuln_ns, vuln_ew] where each is True/False
    """
    if v is None:
        v = ''
    v_upper = v.upper().strip()
    if v_upper not in ('', 'NONE', '-', 'NS', 'N-S', 'EW', 'E-W', 'BOTH', 'ALL'):
        # A value we do not know must not be played as "nobody vulnerable"
        raise ValueError(f"Unknown vul '{v}'. Use None, NS, EW or All")
    vuln_ns = v_upper in ['NS', 'N-S', 'BOTH', 'ALL']
    vuln_ew = v_upper in ['EW', 'E-W', 'BOTH', 'ALL']
    return [vuln_ns, vuln_ew]

random = True
# For some strange reason parameters parsed to the handler must be an array
board_no = []
seed = None
board_no.append(0) 

# Get the path to the config file
config_path = get_execution_path()
    
parser = argparse.ArgumentParser(description="Game API")
parser.add_argument("--host", default=os.environ.get("BEN_HOST", "localhost"), help="Hostname for appserver")
parser.add_argument("--config", default=os.environ.get("BEN_CONFIG", f"{config_path}/config/default_api.conf"), help="Filename for configuration")
parser.add_argument("--opponent", default="", help="Filename for configuration pf opponents")
parser.add_argument("--verbose", type=str_to_bool, default=False, help="Output samples and other information during play")
parser.add_argument("--port", type=int, default=int(os.environ.get("BEN_PORT", "8085")), help="Port for appserver")
parser.add_argument("--record", type=str_to_bool, default=True, help="Recording of responses")
parser.add_argument("--seed", type=int, default=42, help="Seed for random")
parser.add_argument("--matchpoint", type=str_to_bool, default=None, help="Playing match point")
parser.add_argument("--nolimit", type=str_to_bool, default=str_to_bool(os.environ.get("BEN_NOLIMIT", "False")), help="Removed limit on number of requests to the API")
parser.add_argument("--allowed-hosts", type=str, default=None, help="Comma-separated list of allowed Host header values (e.g. 'localhost,ben,myhost.example.com'). Default: localhost,127.0.0.1. Use '*' to allow all hosts.")
parser.add_argument("--ddsrecord", default=None, help="Record every DDS call to this file for later benchmarking with ddsreplay.py (.gz compresses; a directory gets one file per process). Records are not tagged with a board here - requests are served concurrently.")

# When running under gunicorn, sys.argv contains gunicorn's args (including --config
# which collides with our --config flag). Use env vars exclusively in that case.
if 'gunicorn' in sys.argv[0]:
    args = parser.parse_args([])  # Parse with no args, use env var defaults
else:
    args, _ = parser.parse_known_args()

# Before any DDSolver is built, so nothing is missed.
DDSRecorder.configure(args.ddsrecord)

configfile = args.config
opponentfile = args.opponent
verbose = args.verbose
port = args.port
record = args.record
matchpoint = args.matchpoint
seed = args.seed
nolimit = args.nolimit

np.set_printoptions(precision=2, suppress=True, linewidth=200)

print(f"{Fore.CYAN}{datetime.datetime.now():%Y-%m-%d %H:%M:%S} gameapi.py - Version {version}{Fore.RESET}")
if util.is_pyinstaller_executable():
    print(f"Running inside a PyInstaller-built executable. {platform.python_version()}")
else:
    print(f"Running in a standard Python environment: {platform.python_version()}")

print(f"Python version: {sys.version}{Fore.RESET} {verbose}")

if sys.platform == 'win32':
    # Print the PythonNet version
    sys.stderr.write(f"PythonNet: {util.get_pythonnet_version()}\n") 
    sys.stderr.write(f"{util.check_dotnet_version()}\n") 

sys.stderr.write(f"NumPy Version : {np.__version__}\n")

configuration = conf.load(configfile)

# Under preload_app = True (BEN_DEFER_WORKER_INIT=1), pre-import TensorFlow in
# the single-threaded master ONLY if the active config references .keras/.h5
# models, so TF2 workers keep CoW sharing of libtensorflow while pure-ONNX
# workers never import TensorFlow at all.
def _config_uses_tf_models(cfg):
    for section in ('bidding', 'cardplay', 'lead', 'contract', 'eval'):
        if not cfg.has_section(section):
            continue
        for _, val in cfg.items(section):
            if isinstance(val, str) and val.strip().lower().endswith(('.keras', '.h5', '.pb')):
                return True
    return False

if os.environ.get("BEN_DEFER_WORKER_INIT") == "1" and _config_uses_tf_models(configuration):
    import tensorflow as _tf_preload  # noqa: F401

if 'tensorflow' in sys.modules:
    _tf = sys.modules['tensorflow']
    try:
        keras_version = _tf.keras.__version__
    except AttributeError:
        keras_version = "Not integrated with TensorFlow"
    sys.stderr.write(f"Loading TensorFlow {_tf.__version__} - Keras version: {keras_version}\n")
else:
    sys.stderr.write("TensorFlow not imported (lazy-loaded only if .keras models are configured)\n")

try:
    if (configuration["models"]['tf_version'] == "2"):
        from nn.models_tf2 import Models
    else: 
        # Default to version 1. of Tensorflow
        from nn.models_tf2 import Models
except KeyError:
        # Default to version 1. of Tensorflow
        from nn.models_tf2 import Models

print("Config:", configfile)
if opponentfile != "":
    # Override with information from opponent file before loading models once.
    print("Opponent:", opponentfile)
    configuration.read(opponentfile)
    opponents = Opponents.from_conf(configuration, config_path.replace(os.path.sep + "src",""))
    sys.stderr.write(f"Expecting opponent: {opponents.name}\n")

# Enable model timing for performance analysis
ModelTimer.enabled = True

# The convention cards this server offers are checked here, once, in the master
# process (before fork when preload_app = True), so a missing or malformed card
# is an immediate boot failure rather than a 500 at play time. Pure-Python file
# parsing — loads no native libs and spawns no threads.
if (
    configuration.getboolean('models', 'use_bba', fallback=False)
    or configuration.getboolean('models', 'consult_bba', fallback=False)
    or configuration.getboolean('models', 'use_bba_rollout', fallback=False)
    or configuration.getboolean('models', 'use_bba_to_count_aces', fallback=False)
):
    from bba import cc_registry
    cc_registry.verify_all()
    print(f"Convention cards: {', '.join(cc_registry.keys())}")

models = None
sampler = None
dds = None
_runtime_initialized_pid = None


def init_worker_runtime():
    """Initialize models, sampler, optional native engines, and DDS.

    Called immediately at module import time for standalone runs, or from
    gunicorn's ``post_worker_init`` hook when ``BEN_DEFER_WORKER_INIT=1``
    (``preload_app = True``). Deferring past ``fork()`` keeps the gunicorn
    master strictly single-threaded so TensorFlow's Eigen threadpool,
    NativeAOT EPBot/BBA GC threads, CoreCLR (if enabled), and DDS are never
    inherited across ``fork()``.
    """
    global models, sampler, dds, _runtime_initialized_pid

    pid = os.getpid()
    if _runtime_initialized_pid == pid and models is not None:
        return

    models = Models.from_conf(configuration, config_path.replace(os.path.sep + "src",""), verbose)

    if verbose:
        print("Loading sampler")
    sampler = Sample.from_conf(configuration, verbose)

    # PIMC/ACE use .NET assemblies via pythonnet/CoreCLR. Only import `clr`
    # when PIMC or ACE is actually enabled — importing `clr` unconditionally
    # boots the full .NET CoreCLR runtime (~45-120 MiB + 9 threads per worker)
    # even though BBA uses NativeAOT libEPBot via ctypes.
    need_clr = (
        models.pimc_use_declaring
        or models.pimc_use_defending
        or getattr(models, 'ace_use_declaring', False)
        or getattr(models, 'ace_use_defending', False)
    )
    if need_clr:
        try:
            import clr
            print("pythonnet available — PIMC/ACE enabled")
        except ImportError:
            print("pythonnet not available — disabling PIMC")
            models.pimc_use_declaring = False
            models.pimc_use_defending = False

    if models.use_bba:
        print("Using BBA for bidding")
    else:
        print("Model:   ", os.path.basename(models.bidder_model.model_path))
        print("Opponent:", os.path.basename(models.opponent_model.model_path))

    if matchpoint is not None:
        models.matchpoint = matchpoint

    if models.matchpoint:
        print("Matchpoint mode on")
    else:
        print("Playing IMPS mode")

    if models.use_bba or models.use_bba_to_count_aces or models.consult_bba or models.use_bba_rollout:
        from bba.BBA import BBABotBid
        try:
            bot = BBABotBid(None, None, None, None, None, None, None, None)
            print(f"BBA enabled. Version {bot.version()}")
        except Exception as e:
            print(f"BBA init failed ({e}), disabling BBA — falling back to neural network bidding")
            models.use_bba = False
            models.use_bba_to_count_aces = False
            models.consult_bba = False
            models.use_bba_rollout = False

    if models.use_suitc:
        try:
            from suitc.SuitC import SuitCLib
            suitc = SuitCLib(verbose)
            print(f"SuitC enabled. Version {suitc.version()}")
        except Exception as e:
            print(f"SuitC init failed: {e}")
            models.use_suitc = False

    if models.pimc_use_declaring or models.pimc_use_defending:
        try:
            from pimc.PIMC import BGADLL
            from pimc.PIMCDef import BGADefDLL
            if BGADLL.get_dll() is not None:
                pimc = BGADLL(None, None, None, None, None, None, None)
                pimcdef = BGADefDLL(None, None, None, None, None, None, None, None)
                print(f"PIMC enabled. Version {pimc.version()} DDS: {pimc.dds_backend()}")
                print(f"PIMCDef enabled. Version {pimcdef.version()}")
            else:
                print("PIMC/PIMCDef disabled (BGADLL not available for this platform)")
                models.pimc_use_declaring = False
                models.pimc_use_defending = False
        except Exception as e:
            print(f"PIMC/PIMCDef init failed: {e}")
            models.pimc_use_declaring = False
            models.pimc_use_defending = False

    if getattr(models, 'ace_use_declaring', False) or getattr(models, 'ace_use_defending', False):
        try:
            from ace.ACE import ACEDLL
            ace = ACEDLL(None, None, None, None, None, None, None)
            from ace.ACEDef import ACEDefDLL
            acedef = ACEDefDLL(None, None, None, None, None, None, None, None)
            print(f"ACE enabled. Version {ace.version()}")
            print(f"ACEDef enabled. Version {acedef.version()}")
        except (Exception, SystemExit) as e:
            print(f"ACE init failed: {e} — disabling ACE, falling back to PIMC/NN")
            models.ace_use_declaring = False
            models.ace_use_defending = False

    if getattr(models, 'cardbot', None) is not None:
        cb_cfg = models.cardbot.cfg
        sides = [s for s in ('declaring', 'defending', 'lead') if getattr(models, f'cardbot_use_{s}', False)]
        print(
            f"Cardbot enabled. Sides={','.join(sides) or 'none'} "
            f"worlds={cb_cfg.worlds} pool={cb_cfg.pool} "
            f"play_w=(decl={cb_cfg.effective_play_weight(True)},def={cb_cfg.effective_play_weight(False)}) "
            f"lead_w=(decl={cb_cfg.effective_lead_weight(True)},def={cb_cfg.effective_lead_weight(False)})"
        )

    from ddsolver.ddssolver import DDSSolver
    env_dds_threads = os.environ.get("BEN_DDS_MAX_THREADS")
    if env_dds_threads is not None and env_dds_threads != "":
        dds_max_threads = int(env_dds_threads)
    else:
        dds_max_threads = configuration.getint('dds', 'dds_max_threads', fallback=0)
    # When auto-sizing (0) on Linux, cap DDS threads to floor(affinity_cpus / workers)
    # (minimum 1) so neither 1:1 pinned workers nor oversubscribed unpinned workers
    # (workers > len(cpu_list)) allocate multi-core transposition tables per worker.
    if dds_max_threads == 0 and hasattr(os, "sched_getaffinity"):
        try:
            affinity_cpus = len(os.sched_getaffinity(0))
            ben_workers = max(1, int(os.environ.get("BEN_WORKERS", "1")))
            if affinity_cpus > 0:
                dds_max_threads = max(1, affinity_cpus // ben_workers)
        except (OSError, ValueError):
            pass
    dds = DDSSolver(max_threads=dds_max_threads)
    print(f"DDSSolver enabled. Version {dds.version()} Max threads {dds_max_threads}")

    print(f"Setting seed = {seed}")
    np.random.seed(seed)
    if 'tensorflow' in sys.modules:
        sys.modules['tensorflow'].random.set_seed(seed)
    _runtime_initialized_pid = pid


if os.environ.get("BEN_DEFER_WORKER_INIT") != "1":
    init_worker_runtime()

log_file_path = os.path.join(config_path, 'logs')
if not os.path.exists(log_file_path):
    os.makedirs(log_file_path)
    print(f"Directory '{log_file_path}' created.")

host = args.host
print(f'http://{host}:{port}/')

app = Flask(__name__)
CORS(app) 

# --- Configure Flask-Limiter ---
def is_internal_request():
    """Exempt internal requests from rate limiting (localhost and private networks)"""
    from flask import request
    remote_addr = request.remote_addr or ''
    # Exempt localhost (IPv4 and IPv6)
    if remote_addr in ('127.0.0.1', '::1', 'localhost'):
        return True
    # Exempt private network ranges (RFC 1918)
    if remote_addr.startswith('192.168.') or \
       remote_addr.startswith('10.') or \
       remote_addr.startswith('172.16.') or \
       remote_addr.startswith('172.17.'):  # Docker default bridge
        return True
    return False

limiter = Limiter(
    app=app,
    key_func=get_remote_address,  # Limits based on the remote IP address
    default_limits=["20000 per day", "5000 per hour", "100 per minute"],
    enabled=not nolimit
    # storage_uri="memory://" # Default, suitable for single-process test server.
                               # For production with multiple workers, use Redis or Memcached:
                               # "redis://localhost:6379"
)
# Initialize the lock
model_lock_bid = Lock()

# /play uses a BoundedSemaphore instead of a plain Lock so multiple TF
# inferences can run concurrently within a single gunicorn worker. This
# was previously unsafe — concurrent first-calls to a @tf.function race
# on the trace cache and corrupt state (the failure mode that killed
# PR #75's `BoundedSemaphore(2)` experiment). It is now safe because
# `gunicorn.conf.py:post_worker_init` calls `Models.warm_up()` once per
# worker after fork, populating every trace before any real request
# arrives. Concurrent calls hit the cached ConcreteFunction.
#
# Tunable via BEN_PLAY_CONCURRENCY (default 2). Set to 1 to revert to
# Lock-equivalent serialization without redeploying — the BoundedSemaphore
# raises ValueError on over-release, surfacing acquire/release mistakes
# that a plain Semaphore would silently swallow.
_play_concurrency = max(1, int(os.environ.get("BEN_PLAY_CONCURRENCY", "2")))
model_lock_play = BoundedSemaphore(_play_concurrency)
# Set up logging
class PrefixedTimedRotatingFileHandler(TimedRotatingFileHandler):
    def __init__(self, prefix, when='midnight', interval=1, backupCount=0):
        self.prefix = prefix
        filename = self.get_filename()
        super().__init__(filename, when, interval, backupCount)

    def get_filename(self):
        date_str = datetime.datetime.now().strftime('%Y-%m-%d')
        return f"{self.prefix}-{host}-{port}-{date_str}.log"

    def doRollover(self):
        self.stream.close()
        self.baseFilename = self.get_filename()
        self.mode = 'a'
        self.stream = self._open()

def hand_problem(hand):
    # Why the text is not a hand of 13 cards, or None. Checked before the hand reaches the
    # bidder or the sampler: with EPBot switched off nothing else looks at it, a 12-card hand
    # was bid as if it were whole, and on /lead the sampler never finished dealing the other
    # three hands.
    suits = hand.split('.')
    if len(suits) != 4:
        return f"{hand} should have 4 suits delimited by ."
    count = 0
    for suit, holding in zip("SHDC", suits):
        for rank in holding:
            if rank not in "AKQJT98765432":
                return f"{suit}{rank} is not a card"
            if holding.count(rank) > 1:
                return f"{suit}{rank} is there twice"
        count += len(holding)
    if count != 13:
        return f"{hand} has {count} cards, not 13"
    return None


def deal_problem(hand_str, dummy_str, cards):
    # Why the hand, dummy and played cards cannot be one deal, or None. Checked before
    # anything reaches DDS, which rejects a duplicated card with an error the caller
    # would only see as a failed solve.
    holder = {}
    for who, hand in (("hand", hand_str), ("dummy", dummy_str)):
        suits = hand.split('.')
        if len(suits) != 4:
            return f"{who} {hand} should have 4 suits"
        for suit, holding in zip("SHDC", suits):
            for rank in holding.upper():
                card = suit + rank
                if card in holder:
                    where = f"twice in {who}" if holder[card] == who else f"in both {holder[card]} and {who}"
                    return f"{card} is {where}"
                holder[card] = who
    upper = [card.upper() for card in cards]
    for card in set(upper):
        if upper.count(card) > 1:
            return f"{card} is played twice"
    return None


def get_random_generator(hand):
    hash_integer  = calculate_seed(hand)         
    return np.random.default_rng(hash_integer)

def replace_x(input_str, rng, dummy, cards, n_cards):
    # Function to replace 'x' in a section with unique digits
    def replace_in_section(suit, section, dummy, cards):
        digits_used = set()  # To keep track of used digits in this section
        for cards in cards:
            if cards[0] == "SHDC"[suit]:
                if cards[1].isdigit():
                    digits_used.add(str(cards[1]))
        for char in dummy:  
            if char.isdigit():
                digits_used.add(char)
        result = []
        for char in section:
            if char == 'X':
                # Generate a unique digit not already used in this section
                digit = None
                while digit is None or digit in digits_used:
                    digit = str(rng.integers(2, 15 - (n_cards // 4)))  # Random digit as string
                digits_used.add(digit)  # Mark the digit as used
                result.append(digit)
            else:
                result.append(char)
        
        return ''.join(result)

    # Split the input into sections by '.'
    sections = input_str.split('.')
    dummy_sections = dummy.split('.')
    # Replace 'x' in each section using the corresponding dummy section and pass the index
    replaced_sections = [
        replace_in_section(index, section, dummy_section, cards) 
        for index, (section, dummy_section) in enumerate(zip(sections, dummy_sections))
    ]    
    # Join the sections back with '.'
    return '.'.join(replaced_sections)

# Set up logging
log_handler = PrefixedTimedRotatingFileHandler(prefix='logs/gameapi', when="midnight", interval=1)
log_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
log_handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.addHandler(log_handler)
logger.setLevel(logging.INFO)
logger.propagate = False  # Prevent log messages from going to the root logger

# Allowed hosts validation.
# Requests with a Host header not in this set are rejected with HTTP 444 (silent drop).
# When running in Docker, the container name (e.g. 'ben') is used as the hostname,
# so it must be included here. Use --allowed-hosts to customize, or '*' to allow all.
DEFAULT_ALLOWED_HOSTS = {'localhost', '127.0.0.1', 'bridgearena-ben'}

if args.allowed_hosts == '*':
    ALLOWED_HOSTS = None  # None means allow all
elif args.allowed_hosts:
    ALLOWED_HOSTS = set(h.strip() for h in args.allowed_hosts.split(','))
else:
    ALLOWED_HOSTS = DEFAULT_ALLOWED_HOSTS

class SilentAbort(HTTPException):
    code = 444  # Non-standard code to terminate without response
    description = "No Response"

def log_request_info():
    # Get the host from the request headers
    host = request.headers.get("Host", "").split(':')[0]  # Ignore port number if present
    # Check if the host is allowed (ALLOWED_HOSTS=None means all hosts allowed)
    if ALLOWED_HOSTS is not None and host not in ALLOWED_HOSTS:
        logger.warning(f"Rejected request from host '{host}' - not in ALLOWED_HOSTS. "
                       f"Use --allowed-hosts to add it, or --allowed-hosts '*' to allow all.")
        raise SilentAbort()  # Terminates connection with HTTP 444
    # --- Get the Referer header ---
    # Use .get() with a default value in case the header is not present
    referrer = request.headers.get("Referer", "None") # Use "None" or "" or None as default

    # Log method, URL, and Referer
    # You can format this however you like
    logger.info(f"Request: {request.method} {request.url} Referer: {referrer}")

    # Log POST body (unchanged from your original)
    if request.method == "POST":
        # Consider potential security implications and size of logging raw body data
        try:
            # Decoding might fail if data isn't valid UTF-8, handle potential errors
            # Also consider limiting the size logged
            body_data = request.get_data(as_text=True)
            max_log_len = 500 # Limit logged body size
            logged_body = body_data[:max_log_len] + ('...' if len(body_data) > max_log_len else '')
            logger.info(f"Body: {logged_body}")
        except Exception as e:
            logger.warning(f"Could not decode or log request body: {e}")
            # Fallback to logging raw bytes info if needed
            raw_body = request.get_data()
            logger.info(f"Body (raw bytes, size): {len(raw_body)}")

def log_memory_usage():
    # Get system memory info
    virtual_memory = psutil.virtual_memory()
    available_memory = virtual_memory.available / (1024 ** 2)  # Convert bytes to MB
    print(f"Available memory before request: {available_memory:.2f} MB")

@app.before_request
def log_request_and_memory_info():
    if models is None:
        init_worker_runtime()
    log_request_info()  # Call the request logging function
    #log_memory_usage()  # Call the memory usage logging function

@app.after_request
def log_response_info(response):
    if response.status == 444:  # SilentAbort code, ignore status
        return response
    logger.info(f"Response body: {response.status} {response.get_data()}")
    return response


@app.route('/')
def home():
    html = '<h1><a href="/">Play Now</a></h1>\n'
    return html


@app.route('/metrics')
@limiter.exempt
def metrics():
    """Prometheus exposition for the collectors defined in observability.py.

    Internal Docker network only — Ben never publishes 8085 publicly in
    any environment we run. If that ever changes, gate this route with
    Flask middleware.
    """
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


def _health_bot_factory():
    """Build one EPBot the way BBABotBid.__init__ does, for /health.

    Imported lazily and per call, matching every other BBA call-site in
    this module: `get_dll` caches the loaded assembly, so the cost here
    is one .NET construction, not a DLL load.
    """
    from bba.BBA import BBABotBid

    return BBABotBid.get_dll()["EPBot"]()


@app.route('/health')
@limiter.exempt
def health_check():
    """Solver- and bot-exercising health check — see health.py for the fixtures.

    200 only when a real double-dummy solve through the bot-path
    DDSSolver wrapper returns the expected answer *and* an EPBot
    constructs; 503 otherwise. `/` stayed 200 through the 2026-08-05
    solver outage and a solve-only /health stayed 200 through the
    2026-08-13 EPBot outage, so neither reachability nor a working
    solver may make this endpoint green on its own. Consumers: the
    Dockerfile HEALTHCHECK, the Kamal accessory health-cmd,
    docker-compose, and Bridgearena's BenProbe (every 30-60s each — the
    solve is a 3-card endgame and the bot is one constructor, together
    ~0.3ms warm. The first probe after boot also pays the one-time EPBot
    assembly load, ~210ms, well inside every consumer's timeout).

    limiter-exempt like /metrics: probes are internal-network cadence
    traffic and must never 429 into a false unhealthy.

    On success the body deliberately contains no "error" key —
    scripts/smoke/ben-endpoints.sh greps 200-bodies for that substring
    and treats a match as a broken endpoint.
    """
    report = health.run_health_check(dds, bot_factory=_health_bot_factory)

    if report["ok"]:
        return jsonify({"status": "ok", "elapsed_ms": report["elapsed_ms"]})

    return jsonify({"status": "unhealthy", "error": report["error"]}), 503


@app.route('/systems')
@limiter.exempt
def systems():
    """The convention card keys this server will accept on `file_us`/`file_them`.

    Exists so the two whitelists — this one and the caller's — can be compared
    rather than trusted to have stayed in step. `scripts/smoke/ben-endpoints.sh`
    reads it; limiter-exempt for the same reason `/health` is, being cadence
    traffic from inside the network.
    """
    from bba import cc_registry

    return jsonify({"systems": cc_registry.keys()})


@app.route('/bid')
def bid():
    try:
        t_start = time.time()
        req_models = request_models(request.args.get("tournament"))
        req_sampler = sampler.for_request()
        mp = req_models.matchpoint
        if request.args.get("dealno"):
            dealno = request.args.get("dealno")
            dealno = "{}-{}".format(dealno, datetime.datetime.now().strftime("%Y-%m-%d"))    
        else:
            dealno = "-{}".format(datetime.datetime.now().strftime("%Y-%m-%d"))  
        details = request.args.get("details")
        # First we extract our hand
        hand = request.args.get("hand").replace('_','.').upper()
        if 'X' in hand:
            if '8' in hand or '9' in hand:
                hand = replace_x(hand,get_random_generator(hand), "...", [], req_models.n_cards_play)
            else:
                hand = replace_x(hand,get_random_generator(hand), "...", [], req_models.n_cards_bidding)
        problem = hand_problem(hand)
        if problem:
            return jsonify({"error": f"Not a hand: {problem}"}), 400
        seat = request.args.get("seat")
        # Vulnerability (absolute format: None, NS, EW, All/Both)
        v = request.args.get("vul")
        vuln = parse_vuln(v)
        # And finally the bidding, where we deduct dealer and our position
        dealer = request.args.get("dealer")
        dealer_i = dealer_enum[dealer]
        position_i = dealer_enum[seat]
        ctx = request.args.get("ctx")
        bids = parse_ctx_to_bids(ctx)
        auction = create_auction(bids, dealer_i)
        if bidding.auction_over(auction):
            result = {"message":"Bidding is over"}
            print(result)
            return json.dumps(result)

        if verbose:
            print("Hand: ",hand)
            print("Vuln: ",vuln)
            print("Dealer: ",dealer)
            print("Seat: ",seat)
            print("Auction: ",auction)
        from bba import cc_registry
        use_bba_for_req, file_us, file_them = cc_registry.apply_convention_cards(
            req_models, request.args.get("file_us"), request.args.get("file_them")
        )
        if use_bba_for_req:
            from bba.BBA import BBABotBid
            # Local variables, never written back onto `models`: this is
            # per-request and `models` is shared by every request the worker is
            # serving.
            hint_bot = BBABotBid(file_us, file_them, position_i, hand, vuln, dealer_i, mp, verbose)
            explanations = None
            with lock_timed(model_lock_bid, "bid"):
                bid = hint_bot.bid(auction)
        else:
            hint_bot = BotBid(vuln, hand, req_models, req_sampler, position_i, dealer_i, dds, False, verbose)
            explanations, bba_controlled, preempted = hint_bot.explain_auction(auction)
            hint_bot.bba_is_controlling = bba_controlled
            with lock_timed(model_lock_bid, "bid"):
                bid = _run_in_threadpool(hint_bot.bid, auction)

        result = bid.to_dict()
        if not details:
            if "candidates" in result: del result["candidates"]
            if "samples" in result: del result["samples"]
            if "shape" in result: del result["shape"]
            if "hcp" in result: del result["hcp"]
        else:
            result["explanations"] = explanations

        # Add explanation for the recommended bid
        try:
            auction_with_bid = auction + [bid.bid]
            if use_bba_for_req:
                explanation, alert = hint_bot.explain_last_bid(auction_with_bid)
            else:
                explanation, alert = hint_bot.bbabot.explain_last_bid(auction_with_bid)
            result["explanation"] = explanation
            result["alert"] = str(alert)
            # Also add explanation to the top candidate
            if "candidates" in result and len(result["candidates"]) > 0:
                result["candidates"][0]["explanation"] = explanation
                result["candidates"][0]["alert"] = str(alert)
        except Exception as e:
            if verbose:
                print(f"Could not get explanation for bid: {e}")

        if record: 
            calculations = {"hand":hand, "vuln":vuln, "dealer":dealer, "seat":seat, "auction":auction, "bid":bid.to_dict()}
            logger.info(f"Calculations bid: {json.dumps(calculations)}")
        print(f'Request took {(time.time() - t_start):0.2f} seconds')       
        return json.dumps(result)
    except Exception as e:
        handle_exception(e)
        error_message = "An error occurred: {}".format(str(e))
        return jsonify({"error": error_message}), 400  # HTTP status code 500 for internal server error
    
@app.route('/lead')
def lead():
    try:
        t_start = time.time()
        req_models = request_models(request.args.get("tournament"))
        if request.args.get("file_us") or request.args.get("file_them"):
            from bba import cc_registry
            cc_registry.apply_convention_cards(
                req_models, request.args.get("file_us"), request.args.get("file_them")
            )
        req_sampler = sampler.for_request()
        mp = req_models.matchpoint
        if request.args.get("dealno"):
            dealno = request.args.get("dealno")
            dealno = "{}-{}".format(dealno, datetime.datetime.now().strftime("%Y-%m-%d"))    
        else:
            dealno = "-{}".format(datetime.datetime.now().strftime("%Y-%m-%d"))   
        # First we extract our hand and seat
        hand = request.args.get("hand").replace('_','.').upper()
        details = request.args.get("details")
        if 'X' in hand:
            if '8' in hand or '9' in hand:
                hand = replace_x(hand,get_random_generator(hand), "...", [], req_models.n_cards_play)
            else:
                hand = replace_x(hand,get_random_generator(hand), "...", [], req_models.n_cards_bidding)
            print(hand)
        problem = hand_problem(hand)
        if problem:
            return jsonify({"error": f"Not a hand: {problem}"}), 400
        seat = request.args.get("seat")
        # Vulnerability (absolute format: None, NS, EW, All/Both)
        v = request.args.get("vul")
        vuln = parse_vuln(v)
        # And finally the dealer and bidding
        dealer = request.args.get("dealer")
        dealer_i = dealer_enum[dealer]
        position = dealer_enum[seat]
        ctx = request.args.get("ctx")
        bids = parse_ctx_to_bids(ctx)
        auction = create_auction(bids, dealer_i)
        contract = bidding.get_contract(auction)
        if contract is None:
            result = {"error": "No contract found - auction context (ctx) is required"}
            return json.dumps(result), 400
        decl_i = bidding.get_decl_i(contract)
        if "NESW"[(decl_i + 1) % 4] != seat:
            result = {"message":"Not this player to lead"}
            print(result)
            return json.dumps(result)

        # Allow verbose to be enabled per-request via query parameter
        request_verbose = request.args.get("verbose", "").lower() in ("true", "1", "yes")
        effective_verbose = verbose or request_verbose

        # Find ace and kings
        aceking = {}
        if req_models.use_bba_to_count_aces:
            from bba.BBA import BBABotBid
            bba_bot = BBABotBid(req_models.bba_our_cc, req_models.bba_their_cc, position, hand, vuln, dealer_i, mp, effective_verbose)
            aceking = bba_bot.find_aces(auction)
            if verbose:
                bba_bot.get_sample(auction)

        hint_bot = BotLead(vuln, hand, req_models, req_sampler, position, dealer_i, dds, effective_verbose)
        with lock_timed(model_lock_play, "play"):
            card_resp = _run_in_threadpool(hint_bot.find_opening_lead, auction, aceking)
        user = request.args.get("user")
        #card_resp.who = user
        print("Leading:", card_resp.card.symbol())
        result = card_resp.to_dict()
        if not details:
            if "candidates" in result: del result["candidates"]
            if "samples" in result: del result["samples"]
            if "shape" in result: del result["shape"]
            if "hcp" in result: del result["hcp"]
        if record: 
            calculations = {"hand":hand, "vuln":vuln, "dealer":dealer, "seat":seat, "auction":auction,  "lead":result}
            logger.info(f"Calculations lead: {json.dumps(calculations)}")
        print(f'Request took {(time.time() - t_start):0.2f} seconds')       
        return json.dumps(result)
    except Exception as e:
        handle_exception(e)
        error_message = "An error occurred: {}".format(str(e))
        return jsonify({"error": error_message}), 400  # HTTP status code 500 for internal server error


@app.route('/play')
@limiter.limit("10000/hour;100/minute", exempt_when=is_internal_request)
def play():
    try:
        t_start = time.time()
        req_models = request_models(request.args.get("tournament"))
        if request.args.get("file_us") or request.args.get("file_them"):
            from bba import cc_registry
            cc_registry.apply_convention_cards(
                req_models, request.args.get("file_us"), request.args.get("file_them")
            )
        req_sampler = sampler.for_request()
        mp = req_models.matchpoint
        if request.args.get("dealno"):
            dealno = request.args.get("dealno")
            dealno = "{}-{}".format(dealno, datetime.datetime.now().strftime("%Y-%m-%d"))    
        else:
            dealno = "-{}".format(datetime.datetime.now().strftime("%Y-%m-%d"))        
        # First we extract the hands and seat
        hand_str = request.args.get("hand").replace('_','.')
        dummy_str = request.args.get("dummy").replace('_','.')
        played = request.args.get("played")
        details = request.args.get("details")
        cards = [played[i:i+2] for i in range(0, len(played), 2)]
        #print(played)
        #print(cards, len(cards))
        if len(cards) > 51:
            result = {"message": "Game is over, no cards to play"}
            print(result)
            return json.dumps(result)
        if 'X' in hand_str:
            if '8' in hand_str or '9' in hand_str:
                hand_str = replace_x(hand_str,get_random_generator(hand_str), dummy_str, cards, req_models.n_cards_play)
            else:
                hand_str = replace_x(hand_str,get_random_generator(hand_str), dummy_str, cards, req_models.n_cards_bidding)
            print(hand_str)
        if hand_str == dummy_str:
            result = {"message":"Hand and dummy are identical"}
            print(result)
            return json.dumps(result)

        if "" == dummy_str:
            result = {"message":"No dummy provided"}
            print(result)
            return json.dumps(result)

        problem = hand_problem(dummy_str.upper())
        if problem:
            return jsonify({"error": f"Dummy is not a hand: {problem}"}), 400

        problem = hand_problem(hand_str.upper())
        if problem:
            return jsonify({"error": f"Not a hand: {problem}"}), 400

        problem = deal_problem(hand_str, dummy_str, cards)
        if problem:
            result = {"error": f"Not a possible deal: {problem}"}
            print(result)
            return json.dumps(result), 400

        seat = request.args.get("seat")
        # Vulnerability (absolute format: None, NS, EW, All/Both)
        v = request.args.get("vul")
        vuln = parse_vuln(v)
        # And finally the bidding, where we deduct dealer and our position
        dealer = request.args.get("dealer")
        dealer_i = dealer_enum[dealer]
        position_i = dealer_enum[seat]
        ctx = request.args.get("ctx")
        bids = parse_ctx_to_bids(ctx)
        # Validate number of cards played according to position
        auction = create_auction(bids, dealer_i)
        contract = bidding.get_contract(auction)
        if contract is None:
            result = {"error": "No contract found - auction context (ctx) is required"}
            return json.dumps(result), 400
        decl_i = bidding.get_decl_i(contract)
        strain_i = bidding.get_strain_i(contract)
        user = request.args.get("user")
        play_pbn_format = request.args.get("format")
        if request.args.get("format"):
            play_pbn_format = request.args.get("format").lower() == "true"
        else:
            play_pbn_format = False

        if play_pbn_format:
            cards = extract_from_pbn(cards, strain_i)

        # Hand is following N,E,S,W
        hands = ['...', '...', '...', '...']
        hands[position_i] = hand_str
        if ((decl_i + 2) % 4) == position_i:
            # We are dummy
            hands[decl_i] = dummy_str
        else:        
            hands[(decl_i + 2) % 4] = dummy_str

        # Are we declaring
        if decl_i == position_i:
            cardplayer = 3
        if decl_i == (position_i + 2) % 4:
            cardplayer = 1
        if (decl_i + 1) % 4 == position_i:
            cardplayer = 0
        if (decl_i + 3) % 4 == position_i:
            cardplayer = 2
        if cardplayer == 1:
            result = {"message": f"Called as dummy or with wrong dealer / seat {contract}"}
            print(result)
            return json.dumps(result)

        # Allow verbose to be enabled per-request via query parameter
        request_verbose = request.args.get("verbose", "").lower() in ("true", "1", "yes")
        effective_verbose = verbose or request_verbose

        # Per-request phase timings — accumulated by `play_api` and the
        # BBA aceking block below, then logged as a single structured
        # line at the end of the handler.
        timings = {}

        # Find ace and kings, when defending
        # Find ace and kings
        features = {}
        aceking = {}
        if req_models.use_bba_to_count_aces:
            with phase_timed("bba_aceking", timings):
                aceking, explanation, preempted = _get_bba_play_features(
                    req_models.bba_our_cc, req_models.bba_their_cc, position_i, vuln, dealer_i, mp, auction, effective_verbose
                )
                features["aceking"] = aceking
                features["Explanation"] = explanation
                features["preempted"] = preempted
        else:
            features["aceking"] = aceking

        # Play
        _phase_t0 = time.monotonic()
        with lock_timed(model_lock_play, "play"):
            timings["lock_wait"] = time.monotonic() - _phase_t0
            card_resp, player_i, msg = _run_in_threadpool(
                play_api,
                dealer_i, vuln[0], vuln[1], hands, req_models, req_sampler,
                contract, strain_i, decl_i, auction, cards, cardplayer,
                False, features, effective_verbose, timings, False,
            )
        for _p_name, _p_elapsed in timings.items():
            if _p_name not in ("bba_aceking", "lock_wait"):
                BEN_PLAY_PHASE.labels(phase=_p_name).observe(_p_elapsed)
        print("Playing:", card_resp.card.symbol(), msg)
        result = card_resp.to_dict()
        if not details:
            if "candidates" in result: del result["candidates"]
            if "samples" in result: del result["samples"]
            if "shape" in result: del result["shape"]
            if "hcp" in result: del result["hcp"]
        result["player"] = cardplayer
        result["matchpoint"] = mp
        result["MP_or_IMP"] = req_models.use_real_imp_or_mp
        if record:
            calculations = {"hand":hand_str, "dummy":dummy_str, "vuln":vuln, "dealer":dealer, "seat":seat, "auction":auction, "play":result}
            logger.info(f"Calculations play: {json.dumps(calculations)}")
        total_s = time.time() - t_start
        breakdown = " ".join(f"{k}={v:.3f}" for k, v in sorted(timings.items()))
        logger.info(f"play.timings total={total_s:.3f} {breakdown} cards_played={len(cards)}")
        print(f'Request took {total_s:0.2f} seconds [{breakdown}]')
        return json.dumps(result)
    except Exception as e:
        print(e)
        handle_exception(e)
        error_message = "An error occurred: {}".format(str(e))
        return jsonify({"error": error_message}), 400  # HTTP status code 500 for internal server error

def get_binary_contract(position, vuln, hand_str, dummy_str, n_cards=32):
    X = np.zeros(2 + 2 * n_cards, dtype=np.float16)

    v_we = vuln[0] if position % 2 == 0 else vuln[1]
    v_them = vuln[1] if position % 2 == 0 else vuln[0]
    vuln = np.array([[v_we, v_them]], dtype=np.float16)
    
    hand = binary.parse_hand_f(n_cards)(hand_str).reshape(n_cards)
    dummy = binary.parse_hand_f(n_cards)(dummy_str).reshape(n_cards)
    ftrs = np.concatenate((
        vuln,
        [hand],
        [dummy],
    ), axis=1)
    X = ftrs
    return X


@app.route('/cuebidscores', methods=['POST'])
def cuebidscores():
    t_start = time.time()
    data = request.get_json()
    # Create a filename with the current date
    date_str = time.strftime("%Y-%m-%d")  # Format: YYYY-MM-DD
    filename = f'logs/cuebidscores_{date_str}.log'
    
    # Ensure the logs directory exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    # Write or append data to the file
    with open(filename, 'a') as file:
        file.write(json.dumps(data) + '\n')
    
    # log request to log file
    print(data)
    result = {}
    if record: 
        logger.info(f"cuebidscores: {data}")
    print(f'Request took {(time.time() - t_start):0.2f} seconds')       
    return json.dumps(result),200


@app.route('/cuebid', methods=['POST'])
def cuebid():
    t_start = time.time()
    req_models = request_models()
    req_sampler = sampler.for_request()
    # Override defaults on the per-request sampler copy as cuebids must finish 8 boards within 9 mins
    req_sampler.no_samples_when_no_search = True
    req_sampler.sample_boards_for_auction = 5000
    data = request.get_json()
    # log request to log file

    if not data:
        return jsonify({"error": "Invalid or missing JSON"}), 400
    #{"dealer":"N","auction":["1H","Pass"],"vuln":"EW","hand":"95.T982.A5.AKJ85","sysNS":"GAVIN_ADVANCED","sysEW":"DEFAULT","conventions":[]}}}
    dealer = data["dealer"]
    auction_input= data["auction"]
    vuln_input = data["vuln"]
    hand = data["hand"]
    turn = data["turn"]
    #{ "bid": "3H", "partnerBidAlert": "4-5!S", "partnerBidAlertArtificial": false, "alert": "3-5!H 1+!C\\nSlam Try\\nForcing one", "artificial": false}
    dealer_i = dealer_enum[dealer]
    position_i = (dealer_i + len(auction_input)) % 4
    auction = ['PAD_START'] * dealer_i + [bid.upper() for bid in auction_input]
    auction = [bid.upper().replace('--', "PASS").replace('DB', 'X').replace('RD', 'XX').replace("NT","N") for bid in auction]

    vuln_ns = vuln_input == 'NS' or vuln_input == 'ALL'
    vuln_ew = vuln_input == 'EW' or vuln_input == 'ALL'

    vuln = [vuln_ns, vuln_ew]

    if req_models.use_bba:
        from bba.BBA import BBABotBid
        hint_bot = BBABotBid(req_models.bba_our_cc, req_models.bba_their_cc, position_i, hand, vuln, dealer_i, req_models.matchpoint, verbose)
    else:
        hint_bot = BotBid(vuln, hand, req_models, req_sampler, position_i, dealer_i, dds, False, verbose)
        explanations, bba_controlled, preempted = hint_bot.explain_auction(auction, dealer_i)
        hint_bot.bba_is_controlling = bba_controlled
    with lock_timed(model_lock_bid, "bid"):
        bid = hint_bot.bid(auction)
    result = bid.to_dict()
    explanation = ""
    aler = False
    if explain:
        auction.append(bid.bid)
        if models.use_bba:
            explanation, alert = hint_bot.explain_last_bid(auction)
        else:
            explanation, alert = hint_bot.bbabot.explain_last_bid(auction)
        result["explanation"] = explanation
    result = {"bid": bid.bid.replace("PASS","Pass"), "alert": explanation, "artificial" : alert}
    if record: 
        calculations = {"hand":hand, "vuln":vuln, "dealer":dealer, "turn":turn, "auction":auction, "bid":bid.to_dict()}
        logger.info(f"Calculations cuebid: {json.dumps(calculations)}")

    print(f'Request took {(time.time() - t_start):0.2f} seconds')       
    return json.dumps(result),200

def _bba_available(req_models):
    return bool(
        getattr(req_models, "use_bba", False)
        or getattr(req_models, "consult_bba", False)
        or getattr(req_models, "use_bba_rollout", False)
        or getattr(req_models, "use_bba_to_count_aces", False)
    )


@app.route('/explain')
def explain():
    t_start = time.time()
    req_models = request_models(request.args.get("tournament"))
    if not _bba_available(req_models):
        return json.dumps({"explanation": "Bid explanation requires BBA module (enable BBA in config)", "Alert": False}), 200
    from bba.BBA import BBABotBid
    # First we extract the hands and seat
    seat = request.args.get("seat")
    # Vulnerability (absolute format: None, NS, EW, All/Both)
    v = request.args.get("vul")
    vuln = parse_vuln(v)
    mp = req_models.matchpoint
    # And finally we deduct our position
    position_i = dealer_enum[seat]
    dealer = request.args.get("dealer")
    dealer_i = dealer_enum[dealer]
    from bba import cc_registry
    # An explanation must be read against the card the auction was *bid* under,
    # so the caller passes the table's pair here exactly as it does to `/bid`.
    # Local variables for the same reason they are there.
    file_us = cc_registry.resolve(request.args.get("file_us"), req_models.bba_our_cc)
    file_them = cc_registry.resolve(request.args.get("file_them"), req_models.bba_their_cc)
    if verbose:
        print("file_us", file_us, "file_them", file_them)
    bot = BBABotBid(file_us, file_them, position_i, "KJ53.KJ7.AT92.K5", vuln, dealer_i, mp, verbose)
    ctx = request.args.get("ctx")
    bids = parse_ctx_to_bids(ctx)

    auction = create_auction(bids, dealer_i)

    explanation, alert = bot.explain_last_bid(auction)
    
    result = {"explanation": explanation, "Alert": alert} # explaination
    print(f'Request took {(time.time() - t_start):0.2f} seconds')       

    return json.dumps(result)
@app.route('/explain_auction')
def explain_auction():
    t_start = time.time()
    req_models = request_models(request.args.get("tournament"))
    if not _bba_available(req_models):
        return json.dumps({"explanation": "Auction explanation requires BBA module (enable BBA in config)", "Alert": False}), 200
    from bba.BBA import BBABotBid
    # First we extract the hands and seat
    seat = request.args.get("seat")
    # Vulnerability (absolute format: None, NS, EW, All/Both)
    v = request.args.get("vul")
    vuln = parse_vuln(v)
    mp = req_models.matchpoint
    # And finally we deduct our position
    position_i = dealer_enum[seat]
    dealer = request.args.get("dealer")
    dealer_i = dealer_enum[dealer]
    from bba import cc_registry
    # An explanation must be read against the card the auction was *bid* under,
    # so the caller passes the table's pair here exactly as it does to `/bid`.
    # Local variables for the same reason they are there.
    file_us = cc_registry.resolve(request.args.get("file_us"), req_models.bba_our_cc)
    file_them = cc_registry.resolve(request.args.get("file_them"), req_models.bba_their_cc)
    if verbose:
        print("file_us", file_us, "file_them", file_them)
    bot = BBABotBid(file_us, file_them, position_i, "KJ53.KJ7.AT92.K5", vuln, dealer_i, mp, verbose)
    ctx = request.args.get("ctx")
    bids = parse_ctx_to_bids(ctx)

    auction = create_auction(bids, dealer_i)

    explanation, bba_controlled, preempted = bot.explain_auction(auction)
    
    # Create the HTML list
    html_list = '<ul>\n'  # Start the unordered list
    for item in explanation:
        key, value = item  # Unpack the tuple
        html_list += f'  <li>{key} {value}</li>\n'  # Add formatted tuple as list item
    html_list += '</ul>'  # Close the unordered list


    result = {"explanation": html_list, "bba_controlled": bba_controlled} # explaination
    print(f'Request took {(time.time() - t_start):0.2f} seconds')       

    return json.dumps(result)
@app.route('/bids')
@limiter.limit("10000/hour;100/minute", exempt_when=is_internal_request)
def bids():
    t_start = time.time()
    # Through the registry, never joined onto a path. This used to be
    # `os.path.join(base_path, "BBA/CC/" + request.args.get("file_us"))`, which
    # walks out of the directory on `../` for the asking and — because
    # `load_ccs` exited the process on a file it could not open — took the
    # worker with it. See `bba/cc_registry.py`.
    from bba import cc_registry
    file_us = cc_registry.resolve(request.args.get("file_us"), models.bba_our_cc)
    file_them = cc_registry.resolve(request.args.get("file_them"), models.bba_their_cc)

    from bba.BBA import BBABotBid
    if verbose:
        print("file_us", file_us, "file_them", file_them)
    dealer_i = 0
    position_i = 0
    mp = False
    vuln = [False, False]
    bot = BBABotBid(file_us, file_them, position_i, "KJ53.KJ7.AT92.K5", vuln, dealer_i, mp, verbose)
    ctx = request.args.get("ctx").replace('*','').replace("XX","Rd").replace("X","Db").replace('-','').upper().replace("P","--")
    # Split the string into chunks of every second character
    bids = [ctx[i:i+2] for i in range(0, len(ctx), 2)]

    auction = create_auction(bids, dealer_i)
    print("auction", auction, ctx)

    result = bot.list_bids(auction)
    
    print(f'Request took {(time.time() - t_start):0.2f} seconds')       

    return json.dumps(result)

@app.route('/contract')
def contract():
    try:
        t_start = time.time()
        # First we extract the hands and seat
        hand_str = request.args.get("hand").replace('_','.')
        dummy_str = request.args.get("dummy").replace('_','.')
        if 'X' in hand_str:
            hand_str = replace_x(hand_str,get_random_generator(hand_str), dummy_str, [], models.n_cards_bidding)
        if 'X' in dummy_str:
            dummy_str = replace_x(dummy_str,get_random_generator(dummy_str), hand_str, [], models.n_cards_bidding)
        seat = request.args.get("seat")
        # Vulnerability (absolute format: None, NS, EW, All/Both)
        v = request.args.get("vul")
        vuln = parse_vuln(v)
        # And finally we deduct our position
        position_i = dealer_enum[seat]
        X = get_binary_contract(position_i, vuln, hand_str, dummy_str, models.n_cards_bidding)
        result = {}
        with lock_timed(model_lock_bid, "bid"):
            if verbose:
                print(position_i, vuln, hand_str, dummy_str)
                print(X)
            contract_id = models.contract_model.pred_fun(X)
            if hasattr(contract_id, 'numpy'):
                contract_id = contract_id.numpy()
            for i in range(len(contract_id[0])):
                if contract_id[0][i] > 0.05:
                    y = np.zeros(5)
                    suit = bidding.ID2BID[i][1]
                    strain_i = 'NSHDC'.index(suit)
                    y[strain_i] = 1
                    Xt = [np.concatenate((X[0], y), axis=0)]
                    tricks = models.trick_model.pred_fun(Xt)
                    if hasattr(tricks, 'numpy'):
                        tricks = tricks.numpy()
                    for j in range(14):
                        if tricks[0][j] > 0.05:
                            if bidding.ID2BID[i] in result:
                                # Append new data to the existing entry
                                result[bidding.ID2BID[i]]["Tricks"].append(j)
                                result[bidding.ID2BID[i]]["Percentage"].append(round(float(tricks[0][j]), 2))
                            else:
                                # Create a new entry
                                result[bidding.ID2BID[i]] = {
                                    "score": round(float(contract_id[0][i]), 2),
                                    "Tricks": [j],
                                    "Percentage": [round(float(tricks[0][j]), 2)]
                                }                    

            print(f'Request took {(time.time() - t_start):0.2f} seconds')       
        return json.dumps(result)    
    except Exception as e:
        print(e)
        handle_exception(e)
        error_message = "An error occurred: {}".format(str(e))
        return jsonify({"error": error_message}), 400  # HTTP status code 500 for internal server error

@app.route('/claim')
def claim():
    try:
        t_start = time.time()
        claim = int(request.args.get("tricks"))
        # First we extract the hands and seat
        hand_str = request.args.get("hand").replace('_','.')
        dummy_str = request.args.get("dummy").replace('_','.')
        played = request.args.get("played")
        details = request.args.get("details")
        cards = [played[i:i+2] for i in range(0, len(played), 2)]
        #print(played)
        #print(cards, len(cards))
        if len(cards) > 51:
            result = {"message": "Game is over, no claim"}
            print(result)
            return json.dumps(result)
        if hand_str == dummy_str:
            result = {"message":"Hand and dummy are identical"}
            print(result)
            return json.dumps(result)

        if "" == dummy_str:
            result = {"message":"No dummy provided"}
            print(result)
            return json.dumps(result)

        problem = deal_problem(hand_str, dummy_str, cards)
        if problem:
            result = {"error": f"Not a possible deal: {problem}"}
            print(result)
            return json.dumps(result), 400

        seat = request.args.get("seat")
        # Vulnerability (absolute format: None, NS, EW, All/Both)
        v = request.args.get("vul")
        vuln = parse_vuln(v)
        # And finally the bidding, where we deduct dealer and our position
        dealer = request.args.get("dealer")
        dealer_i = dealer_enum[dealer]
        position_i = dealer_enum[seat]
        ctx = request.args.get("ctx")
        bids = parse_ctx_to_bids(ctx)
        # Validate number of cards played according to position
        auction = create_auction(bids, dealer_i)
        contract = bidding.get_contract(auction)
        if contract is None:
            result = {"error": "No contract found - auction context (ctx) is required"}
            return json.dumps(result), 400
        decl_i = bidding.get_decl_i(contract)
        strain_i = bidding.get_strain_i(contract)
        user = request.args.get("user")
        play_pbn_format = request.args.get("format")
        if request.args.get("format"):
            play_pbn_format = request.args.get("format").lower() == "true"
        else:
            play_pbn_format = False

        if play_pbn_format:
            cards = extract_from_pbn(cards, strain_i)

        # Hand is following N,E,S,W
        hands = ['...', '...', '...', '...']
        hands[position_i] = hand_str
        if ((decl_i + 2) % 4) == position_i:
            # We are dummy
            hands[decl_i] = dummy_str
        else:        
            hands[(decl_i + 2) % 4] = dummy_str

        # Are we declaring
        if decl_i == position_i:
            cardplayer = 3
        if decl_i == (position_i + 2) % 4:
            cardplayer = 1
        if (decl_i + 1) % 4 == position_i:
            cardplayer = 0
        if (decl_i + 3) % 4 == position_i:
            cardplayer = 2
        if cardplayer == 1:
            result = {"message": f"Called as dummy or with wrong dealer / seat {contract}"}
            print(result)
            return json.dumps(result)

        #print(hands)
        if not claim:
            claim = 13 - len(cards) // 4
        result = {"tricks": claim}
        # Find ace and kings, when defending
        aceking = {}
        req_models = request_models(request.args.get("tournament"))
        req_sampler = sampler.for_request()

        with lock_timed(model_lock_play, "play"):
            card_resp, player_i, msg = _run_in_threadpool(
                play_api,
                dealer_i, vuln[0], vuln[1], hands, req_models, req_sampler,
                contract, strain_i, decl_i, auction, cards, cardplayer,
                claim, aceking, verbose, None, False,
            )
        result["result"] = msg
        if record: 
            calculations = {"hand":hand_str, "dummy":dummy_str, "vuln":vuln, "dealer":dealer, "seat":seat, "auction":auction, "play":result, "claim":claim}
            logger.info(f"Calculations play: {json.dumps(calculations)}")
        print(f'Request took {(time.time() - t_start):0.2f} seconds')       
        return json.dumps(result)
    except Exception as e:
        print(e)
        handle_exception(e)
        error_message = "An error occurred: {}".format(str(e))
        return jsonify({"error": error_message}), 400 

def extract_from_pbn(cards, strain_i):
    tricks = []
    current_trick = []
            # Use a loop to group every 4 cards as a trick
    for i in range(0, len(cards), 4):
        ct = cards[i:i+4]
        for card in cards[i:i+4]:
            current_trick.append(deck52.encode_card(card))
        if len(ct) == 4:
            tricks.append(current_trick)
            current_trick = []

    if len(tricks) > 0:
        ordered_tricks = [tricks[0]]
        for i in range(1, len(tricks)):
            previous_ordered_trick = ordered_tricks[-1]
            winner_index_in_ordered = deck52.get_trick_winner_i(previous_ordered_trick,  (strain_i - 1) % 5)
                    # Map winner's position back to the original trick's positions
            original_trick = tricks[i - 1]
            winner_card = previous_ordered_trick[winner_index_in_ordered]
            winner_index_in_original = original_trick.index(winner_card)
                    
                    # Rotate the next trick to start with the winner's position in the original order
            next_trick = tricks[i]
            reordered_trick = next_trick[winner_index_in_original:] + next_trick[:winner_index_in_original]
            ordered_tricks.append(reordered_trick)

        pbn_cards = []
        for trick in ordered_tricks:
            for card in trick:
                card = deck52.decode_card(card)
                pbn_cards.append(card)
                
        cards = pbn_cards
        for card in current_trick:
            cards.append(deck52.decode_card(card))
    return cards # HTTP status code 500 for internal server error

@app.route('/double_dummy')
def double_dummy():
    """
    Calculate the full DD table and par score for a deal.

    Parameters:
        hands (str): PBN deal string (4 hands space-separated, no "N:" prefix)
                     e.g. "AK97.K.T3.AK732 QJ8.A95.K63.T42 T654.QJT8.J9.Q85 32.76432.AQ8754.6"
        vul (str): Vulnerability: None/NS/EW/Both/All (default: None)

    Returns:
        JSON with dd_table (tricks per declarer/strain), par_score (NS), par_contract
    """
    try:
        hands_str = request.args.get("hands")
        if not hands_str:
            return jsonify({"error": "Missing 'hands' parameter"}), 400

        hands_str = hands_str.replace('_', '.')
        v = request.args.get("vul", "")
        vuln = parse_vuln(v)

        # Use the DDS library (ddss or fallback dds)
        if dds._fallback:
            from ddsolver import dds as dds_lib
        else:
            from ddsolver import ddss as dds_lib

        tableDealPBN = dds_lib.ddTableDealPBN()
        table = dds_lib.ddTableResults()
        myTable = ctypes.pointer(table)
        tableDealPBN.cards = ("N:" + hands_str).encode('utf-8')

        res = dds_lib.CalcDDtablePBN(tableDealPBN, myTable)
        if res != 1:
            error_message = dds_lib.get_error_message(res)
            return jsonify({"error": f"DDS CalcDDtablePBN error {res}: {error_message}"}), 400

        # Extract DD table from DDS resTable.
        # C struct: int resTable[DDS_STRAINS=5][DDS_HANDS=4] → resTable[strain][hand]
        # But ctypes defines (c_int * 5) * 4 → a [4][5] array with stride 5,
        # so resTable[i][j] in Python uses the wrong stride vs C's stride of 4.
        # Read the flat memory directly with the correct C stride.
        strain_names = ["spades", "hearts", "diamonds", "clubs", "notrump"]
        position_names = ["north", "east", "south", "west"]

        flat = ctypes.cast(ctypes.pointer(table.resTable), ctypes.POINTER(ctypes.c_int))
        dd_table = {}
        for di, pos in enumerate(position_names):
            dd_table[pos] = {}
            for si, strain in enumerate(strain_names):
                # C layout: resTable[strain][hand] at flat offset strain * 4 + hand
                dd_table[pos][strain] = flat[si * 4 + di]

        # Calculate par
        pres = dds_lib.parResults()
        v_code = 0
        if vuln[0]: v_code = 2
        if vuln[1]: v_code = 3
        if vuln[0] and vuln[1]: v_code = 1

        par_score = 0
        par_contract = ""
        par_res = dds_lib.Par(myTable, pres, v_code)
        if par_res == 1:
            par_str = pres.parScore[0].value.decode('utf-8')
            par_score = int(par_str.split()[1])
            par_contract = pres.parContractsString[0].value.decode('utf-8').strip()

        return jsonify({
            "dd_table": dd_table,
            "par_score": par_score,
            "par_contract": par_contract
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 400

# Optional: Custom error handler for rate limit exceeded (HTTP 429)
@app.errorhandler(429)
def ratelimit_handler(e):
    # The `e.description` will contain the limit that was hit.
    return jsonify(error="Rate limit exceeded. Please try again later.", limit=e.description), 429

@app.route('/autoplay')
def autoplay():
    """
    Auto-play a complete board with all 4 hands played by BEN.

    Parameters:
        deal (str): PBN deal string (required) - e.g. "862.62.AQT52.A96 AQJT9.Q875.97.K7 7543.AT943.8.JT8 K.KJ.KJ643.Q5432"
        board (int): Board number 1-16 for dealer/vulnerability (default: 1)
        dealer (str): Optional dealer override (N/E/S/W)
        vul (str): Optional vulnerability override (None/NS/EW/Both)
        bidding_only (str): If "True", return after bidding without card play (default: "False")

    Returns:
        JSON with auction, play, contract, tricks, and score
        If bidding_only=True: JSON with auction, contract, declarer, opening_leader (no play)
    """
    try:
        t_start = time.time()
        ModelTimer.reset()  # Reset timing stats for this request

        # Get parameters
        board_number = request.args.get("board", 1, type=int)
        deal_str = request.args.get("deal")
        dealer_param = request.args.get("dealer")
        vuln_param = request.args.get("vul")
        bidding_only = request.args.get("bidding_only", "False")
        fixed_auction_param = request.args.get("auction")  # Optional: comma-separated bids to use instead of generating

        if deal_str is None:
            return jsonify({"error": "'deal' parameter required"}), 400

        # URL encoding may have converted spaces to + signs
        deal_str = deal_str.replace('+', ' ')

        # Set random seed based on deal hash (same as game.py)
        # This ensures reproducible card play that matches game.py
        hash_integer = calculate_seed(deal_str)
        print(f"[Autoplay] Setting seed based on deal hash: {hash_integer}")
        np.random.seed(hash_integer)
        if 'tensorflow' in sys.modules:
            sys.modules['tensorflow'].random.set_seed(hash_integer)

        req_models = request_models(request.args.get("tournament"))
        req_sampler = sampler.for_request()
        mp = req_models.matchpoint

        # Get dealer and vulnerability from parameters or board number
        if dealer_param:
            dealer = dealer_param.upper()
        else:
            auction_str = deck52.board_dealer_vuln(board_number)
            parts = auction_str.split()
            dealer = parts[0]

        if vuln_param:
            vuln_str = vuln_param
            vuln_ns = vuln_str.upper() in ['NS', 'N-S', 'BOTH', 'ALL']
            vuln_ew = vuln_str.upper() in ['EW', 'E-W', 'BOTH', 'ALL']
        else:
            auction_str = deck52.board_dealer_vuln(board_number)
            parts = auction_str.split()
            vuln_str = parts[1] if len(parts) > 1 else 'None'
            vuln_ns = vuln_str in ['N-S', 'Both']
            vuln_ew = vuln_str in ['E-W', 'Both']

        dealer_i = dealer_enum[dealer]
        hands = deal_str.split()
        vuln = [vuln_ns, vuln_ew]  # Set vuln early so it's available for both bidding and fixed auction paths

        if verbose:
            print(f"[Autoplay] Board: {board_number}, Deal hash: {hash_integer}")
            print(f"[Autoplay] Deal: {deal_str}")
            print(f"[Autoplay] Dealer: {dealer}, Vuln: {vuln_str}")

        # Initialize bid explanations list
        bid_explanations = []

        # Check if a fixed auction was provided (for declare_only/defend_only modes)
        if fixed_auction_param:
            # Parse the fixed auction - expect comma-separated bids or JSON array
            # Format: "Pass,1C,1S,Pass,2C,Pass,Pass,Pass" or similar
            if fixed_auction_param.startswith('['):
                import json
                fixed_bids = json.loads(fixed_auction_param)
            else:
                fixed_bids = [b.strip() for b in fixed_auction_param.split(',')]

            # Normalize bid names
            normalized_bids = []
            for bid in fixed_bids:
                bid_upper = bid.upper().strip()
                if bid_upper in ['PASS', 'P', '--']:
                    normalized_bids.append('PASS')
                elif bid_upper in ['X', 'DBL', 'DOUBLE']:
                    normalized_bids.append('X')
                elif bid_upper in ['XX', 'RDBL', 'REDOUBLE']:
                    normalized_bids.append('XX')
                else:
                    # Convert NT variations
                    bid_normalized = bid_upper.replace('NT', 'N')
                    normalized_bids.append(bid_normalized)

            # Build full auction with PAD_START tokens
            auction = ['PAD_START'] * dealer_i + normalized_bids
            print(f"[Autoplay] Using fixed auction: {normalized_bids}")

            # For fixed auctions, we don't have explanations from the original generation
            # Create empty explanation entries
            current_bidder = dealer_i
            for bid in normalized_bids:
                bid_explanations.append({
                    "bid": bid,
                    "player": ['N','E','S','W'][current_bidder],
                    "explanation": "",
                    "alert": False
                })
                current_bidder = (current_bidder + 1) % 4

        else:
            # Run bidding for all 4 positions
            # Start with PAD_START tokens for positions before dealer
            auction = ['PAD_START'] * dealer_i
            current_bidder = dealer_i
            pass_count = 0

            while True:
                hand = hands[current_bidder]
                vuln = [vuln_ns, vuln_ew]

                if req_models.use_bba:
                    from bba.BBA import BBABotBid
                    hint_bot = BBABotBid(req_models.bba_our_cc, req_models.bba_their_cc, current_bidder, hand, vuln, dealer_i, mp, False)
                else:
                    hint_bot = BotBid(vuln, hand, req_models, req_sampler, current_bidder, dealer_i, dds, False, False)
                    # Initialize bbabot by calling explain_auction (needed for explain_last_bid)
                    try:
                        hint_bot.explain_auction(auction)
                    except Exception as e:
                        print(f"[Autoplay] Failed to initialize bbabot: {e}")

                with lock_timed(model_lock_bid, "bid"):
                    bid_resp = hint_bot.bid(auction)

                bid = bid_resp.bid
                auction.append(bid)

                # Get explanation for this bid
                explanation = ""
                alert = False
                try:
                    if models.use_bba:
                        explanation, alert = hint_bot.explain_last_bid(auction)
                    else:
                        # Re-initialize bbabot with updated auction and get explanation
                        hint_bot.explain_auction(auction)
                        explanation, alert = hint_bot.bbabot.explain_last_bid(auction)
                    if verbose:
                        print(f"[Autoplay] {['N','E','S','W'][current_bidder]} bids {bid}: explanation='{explanation}', alert={alert}")
                except Exception as e:
                    print(f"[Autoplay] Could not get explanation for {['N','E','S','W'][current_bidder]}'s {bid}: {e}")

                bid_explanations.append({
                    "bid": bid,
                    "player": ['N','E','S','W'][current_bidder],
                    "explanation": explanation or "",
                    "alert": alert
                })

                # Check for auction end
                if bid == 'PASS':
                    pass_count += 1
                else:
                    pass_count = 0

                if pass_count >= 3 and len(auction) >= 4:
                    break
                if len(auction) == 4 and all(b == 'PASS' for b in auction):
                    break

                current_bidder = (current_bidder + 1) % 4

        # Get contract
        contract = bidding.get_contract(auction)

        # Handle passed out
        if contract is None:
            # Filter out PAD_START from auction for output
            auction_output = [bid for bid in auction if bid != 'PAD_START']
            result = {
                "deal": deal_str,
                "dealer": dealer,
                "vulnerability": vuln_str,
                "auction": auction_output,
                "auction_with_explanations": bid_explanations,
                "contract": "PASS",
                "declarer": None,
                "tricks": 0,
                "score": 0,
                "ns_score": 0,
                "play": [],
                "elapsed": round(time.time() - t_start, 2)
            }
            print(f'[Autoplay] Passed out - took {(time.time() - t_start):0.2f} seconds')
            print(ModelTimer.get_summary())
            return jsonify(result)

        strain_i = bidding.get_strain_i(contract)
        decl_i = bidding.get_decl_i(contract)
        level = int(contract[0])
        is_decl_vuln = [vuln_ns, vuln_ew, vuln_ns, vuln_ew][decl_i]

        if verbose:
            print(f"[Autoplay] Contract: {contract} by {['N','E','S','W'][decl_i]}")

        # Print PBN after bidding (for use with game.py verification)
        auction_for_pbn = [bid for bid in auction if bid != 'PAD_START']
        print("\n=== PBN AFTER BIDDING (use as input to game.py) ===")
        print(f'[Event "BEN Autoplay"]')
        print(f'[Board "{board_number}"]')
        print(f'[Dealer "{dealer}"]')
        print(f'[Vulnerable "{vuln_str}"]')
        print(f'[Deal "N:{deal_str}"]')
        print(f'[Declarer "{["N","E","S","W"][decl_i]}"]')
        print(f'[Contract "{contract}"]')
        print(f'[Auction "{dealer}"]')
        print(' '.join(auction_for_pbn))
        print("=== END PBN ===\n")

        # If bidding_only mode, return now without card play
        # Check for various true values (True, true, TRUE, 1, yes)
        bidding_only_value = str(bidding_only).upper().strip()
        is_bidding_only = bidding_only_value in ["TRUE", "1", "YES"]

        if verbose:
            print(f"[Autoplay] bidding_only parameter: '{bidding_only}' -> is_bidding_only: {is_bidding_only}")

        if is_bidding_only:
            # Calculate opening leader (LHO of declarer)
            leader_i = (decl_i + 1) % 4
            opening_leader = ['N','E','S','W'][leader_i]

            result = {
                "deal": deal_str,
                "dealer": dealer,
                "vulnerability": vuln_str,
                "auction": auction_for_pbn,
                "auction_with_explanations": bid_explanations,
                "contract": contract,
                "declarer": ['N','E','S','W'][decl_i],
                "opening_leader": opening_leader,
                "bidding_only": True,
                "elapsed": round(time.time() - t_start, 2)
            }
            print(f'[Autoplay] Bidding only: {contract} by {["N","E","S","W"][decl_i]} - took {(time.time() - t_start):0.2f} seconds')
            print(ModelTimer.get_summary())
            return jsonify(result)

        # Run card play
        play_cards = []

        # Opening lead from LHO of declarer
        # leader_nesw is in NESW coordinates (for BotLead), leader_i is in CardPlayer coordinates (for card play tracking)
        leader_nesw = (decl_i + 1) % 4
        leader_i = 0  # Player 0 is always lefty (opening leader) in CardPlayer coordinates

        # Get opening lead
        # Need to find aces first if using BBA
        aceking = {}
        if req_models.use_bba:
            from bba.BBA import BBABotBid
            bba_bot = BBABotBid(req_models.bba_our_cc, req_models.bba_their_cc, leader_nesw, hands[leader_nesw], vuln, dealer_i, mp, False)
            aceking = bba_bot.find_aces(auction)

        with lock_timed(model_lock_play, "play"):
            lead_bot = BotLead(vuln, hands[leader_nesw], req_models, req_sampler, leader_nesw, dealer_i, dds, False)
            lead_resp = _run_in_threadpool(lead_bot.find_opening_lead, auction, aceking)

        opening_lead = lead_resp.card.code()
        play_cards.append(deck52.decode_card(opening_lead))

        # Print play header for comparison with game.py
        print(f"\n=== PLAY (compare with game.py) ===")
        print(f"Opening leader: {['N','E','S','W'][leader_nesw]} (LHO of declarer {['N','E','S','W'][decl_i]})")
        print(f"Trick:   S   W   N   E   Winner")

        if verbose:
            print(f"[Autoplay] Opening lead: {deck52.decode_card(opening_lead)}")

        # Setup card players
        lefty_hand_str = hands[(decl_i + 1) % 4]
        dummy_hand_str = hands[(decl_i + 2) % 4]
        righty_hand_str = hands[(decl_i + 3) % 4]
        decl_hand_str = hands[decl_i]

        # Create PIMC/ACE objects based on model settings (following game.py pattern)
        pimc = [None, None, None, None]

        # ACE takes priority over PIMC if both are enabled
        if getattr(models, 'ace_use_declaring', False):
            from ace.ACE import ACEDLL
            declarer_pimc = ACEDLL(models, dummy_hand_str, decl_hand_str, contract, is_decl_vuln, sampler, verbose)
            pimc[1] = declarer_pimc
            pimc[3] = declarer_pimc
            if verbose:
                print(f"[Autoplay] ACE (declarer) enabled")
        elif getattr(models, 'pimc_use_declaring', False):
            from pimc.PIMC import BGADLL
            declarer_pimc = BGADLL(models, dummy_hand_str, decl_hand_str, contract, is_decl_vuln, sampler, verbose)
            pimc[1] = declarer_pimc
            pimc[3] = declarer_pimc
            if verbose:
                print(f"[Autoplay] PIMC (declarer) enabled")

        if getattr(models, 'ace_use_defending', False):
            from ace.ACEDef import ACEDefDLL
            pimc[0] = ACEDefDLL(models, dummy_hand_str, lefty_hand_str, contract, is_decl_vuln, 0, sampler, verbose)
            pimc[2] = ACEDefDLL(models, dummy_hand_str, righty_hand_str, contract, is_decl_vuln, 2, sampler, verbose)
            if verbose:
                print(f"[Autoplay] ACE (defender) enabled")
        elif getattr(models, 'pimc_use_defending', False):
            from pimc.PIMCDef import BGADefDLL
            pimc[0] = BGADefDLL(models, dummy_hand_str, lefty_hand_str, contract, is_decl_vuln, 0, sampler, verbose)
            pimc[2] = BGADefDLL(models, dummy_hand_str, righty_hand_str, contract, is_decl_vuln, 2, sampler, verbose)
            if verbose:
                print(f"[Autoplay] PIMC (defender) enabled")

        card_players = [
            CardPlayer(req_models, 0, lefty_hand_str, dummy_hand_str, contract, is_decl_vuln, req_sampler, pimc[0], dds, verbose, auction=auction, dealer_i=dealer_i, decl_i=decl_i),
            CardPlayer(req_models, 1, dummy_hand_str, decl_hand_str, contract, is_decl_vuln, req_sampler, pimc[1], dds, verbose, auction=auction, dealer_i=dealer_i, decl_i=decl_i),
            CardPlayer(req_models, 2, righty_hand_str, dummy_hand_str, contract, is_decl_vuln, req_sampler, pimc[2], dds, verbose, auction=auction, dealer_i=dealer_i, decl_i=decl_i),
            CardPlayer(req_models, 3, decl_hand_str, dummy_hand_str, contract, is_decl_vuln, req_sampler, pimc[3], dds, verbose, auction=auction, dealer_i=dealer_i, decl_i=decl_i)
        ]

        # Clear sample cache at start of new hand
        req_sampler.clear_sample_cache()

        # Play all 13 tricks
        player_cards_played = [[] for _ in range(4)]
        player_cards_played52 = [[] for _ in range(4)]
        shown_out_suits = [set() for _ in range(4)]
        discards = [set() for _ in range(4)]
        tricks52 = []
        current_trick52 = [opening_lead]
        current_trick = [deck52.card52to32(opening_lead)]

        # Features dict for play_card
        features = {"aceking": aceking}

        # Opening lead is already in current_trick/current_trick52
        # player_cards_played is only updated AFTER a trick completes (following game.py pattern)
        opening_lead32 = deck52.card52to32(opening_lead)

        # Update card players with opening lead
        card_players[0].hand52[opening_lead] -= 1
        for i, card_player in enumerate(card_players):
            card_player.set_real_card_played(opening_lead, 0, openinglead=True)
            card_player.set_card_played(trick_i=0, leader_i=0, i=0, card=opening_lead32)

        current_player_i = 1  # Dummy plays next after opening lead
        trick_i = 0

        for _ in range(51):  # 51 more cards to play
            cardplayer_i = current_player_i

            # Get play status
            play_status = get_play_status(card_players[cardplayer_i].hand52, current_trick52, strain_i)

            # Check for forced play (singleton in suit)
            card_resp = None
            if play_status == "Forced" and models.autoplaysingleton:
                card = get_singleton(card_players[cardplayer_i].hand52, current_trick52)
                card_resp = CardResp(
                    card=Card.from_code(card),
                    candidates=[],
                    samples=[],
                    shape=-1,
                    hcp=-1,
                    quality=None,
                    who="Forced",
                    claim=-1
                )

            # Check for equivalent cards (follow with same value cards)
            if card_resp is None and play_status == "Follow":
                high, low = get_possible_cards(card_players[cardplayer_i].hand52, current_trick52)
                if high != -1:
                    card = high if cardplayer_i == 3 else low
                    card_resp = CardResp(
                        card=Card.from_code(card),
                        candidates=[],
                        samples=[],
                        shape=-1,
                        hcp=-1,
                        quality=None,
                        who="Follow",
                        claim=-1
                    )

            # Need to do rollout sampling
            if card_resp is None:
                played_cards = [card for row in player_cards_played52 for card in row] + current_trick52

                try:
                    with lock_timed(model_lock_play, "play"):
                        def _step_play():
                            rollout_states, bidding_scores, c_hcp, c_shp, quality, probability_of_occurence, lead_scores, play_scores, logical_play_scores, discard_scores, worlds = req_sampler.init_rollout_states(
                                trick_i, cardplayer_i, card_players, played_cards, player_cards_played,
                                shown_out_suits, discards, features["aceking"], current_trick, opening_lead,
                                auction, card_players[cardplayer_i].hand_str, card_players[cardplayer_i].public_hand_str,
                                [vuln_ns, vuln_ew], req_models, card_players[cardplayer_i].get_random_generator()
                            )
                            card_players[cardplayer_i].check_pimc_constraints(trick_i, rollout_states, quality)
                            return card_players[cardplayer_i].play_card(
                                trick_i, leader_i, current_trick52, tricks52,
                                rollout_states, worlds, bidding_scores, quality, probability_of_occurence,
                                shown_out_suits, play_status, lead_scores, play_scores,
                                logical_play_scores, discard_scores, features
                            )
                        card_resp = _run_in_threadpool(_step_play)
                except Exception as e:
                    # Log the actual error for debugging
                    print(f"[Autoplay] Error in card play at trick {trick_i}, player {cardplayer_i}: {type(e).__name__}: {e}")

                    # Check if this is a PIMC no-playout error - fallback to first legal card
                    is_pimc_error = (
                        (PIMCNoPlayoutErrorDeclarer and isinstance(e, PIMCNoPlayoutErrorDeclarer)) or
                        (PIMCNoPlayoutErrorDefender and isinstance(e, PIMCNoPlayoutErrorDefender)) or
                        "PIMCNoPlayoutError" in type(e).__name__
                    )
                    if is_pimc_error:
                        print(f"[Autoplay] PIMC fallback for player {cardplayer_i} at trick {trick_i}: {e}")
                        # Pick first legal card from hand
                        hand52 = card_players[cardplayer_i].hand52
                        if current_trick52:  # Must follow suit if possible
                            lead_suit = current_trick52[0] // 13
                            suit_cards = [i for i in range(lead_suit * 13, (lead_suit + 1) * 13) if hand52[i] == 1]
                            if suit_cards:
                                fallback_card = suit_cards[0]
                            else:
                                # No cards in lead suit, play any card
                                fallback_card = next(i for i in range(52) if hand52[i] == 1)
                        else:
                            # Leading - play any card
                            fallback_card = next(i for i in range(52) if hand52[i] == 1)
                        card_resp = CardResp(
                            card=Card.from_code(fallback_card),
                            candidates=[],
                            samples=[],
                            shape=-1,
                            hcp=-1,
                            quality=None,
                            who="PIMC Fallback",
                            claim=-1
                        )
                    else:
                        raise  # Re-raise non-PIMC errors

            card52 = card_resp.card.code()
            card32 = deck52.card52to32(card52)
            play_cards.append(deck52.decode_card(card52))

            # Update card players with played card
            for card_player in card_players:
                card_player.set_real_card_played(card52, cardplayer_i)
                card_player.set_card_played(trick_i=trick_i, leader_i=leader_i, i=cardplayer_i, card=card32)

            card_players[cardplayer_i].set_own_card_played52(card52)
            if cardplayer_i == 1:
                for i in [0, 2, 3]:
                    card_players[i].set_public_card_played52(card52)
            if cardplayer_i == 3:
                card_players[1].set_public_card_played52(card52)

            # Add to current trick (player_cards_played is updated only after trick completes)
            current_trick52.append(card52)
            current_trick.append(card32)

            # Check for shown out
            if len(current_trick52) > 1:
                lead_card32 = current_trick[0]
                lead_suit32 = lead_card32 // 8
                card_suit32 = card32 // 8
                if card_suit32 != lead_suit32:  # Player showed out of lead suit
                    shown_out_suits[cardplayer_i].add(lead_suit32)  # Add the lead suit they can't follow
                    discards[cardplayer_i].add((trick_i, card32))

            if len(current_trick52) == 4:
                # Determine trick winner
                # Note: strain_i from bidding uses N=0,S=1,H=2,D=3,C=4
                # But deck52.get_trick_winner_i expects suit indices S=0,H=1,D=2,C=3
                # The formula (strain_i - 1) % 5 converts correctly (N=0 becomes 4 which never matches any suit)
                winner_i = deck52.get_trick_winner_i(current_trick52, (strain_i - 1) % 5)
                winner_pos = (leader_i + winner_i) % 4

                if winner_pos in [0, 2]:  # Defenders (lefty/righty)
                    card_players[0].n_tricks_taken += 1
                    card_players[2].n_tricks_taken += 1
                    # Update PIMC/ACE trick needed for defenders
                    if getattr(models, 'pimc_use_defending', False) or getattr(models, 'ace_use_defending', False):
                        if card_players[0].pimc:
                            card_players[0].pimc.update_trick_needed()
                        if card_players[2].pimc:
                            card_players[2].pimc.update_trick_needed()
                else:  # Declarers (dummy/declarer)
                    card_players[1].n_tricks_taken += 1
                    card_players[3].n_tricks_taken += 1
                    # Update PIMC/ACE trick needed for declarer
                    if getattr(models, 'pimc_use_declaring', False) or getattr(models, 'ace_use_declaring', False):
                        if card_players[3].pimc:
                            card_players[3].pimc.update_trick_needed()

                tricks52.append(current_trick52)

                # Print trick for comparison with game.py
                # Cards are in CardPlayer order: lefty(0), dummy(1), righty(2), declarer(3)
                # Convert to NESW order for PBN output
                cardplayer_to_nesw = [(decl_i + 1) % 4, (decl_i + 2) % 4, (decl_i + 3) % 4, decl_i]
                trick_cards_nesw = [''] * 4
                for i, c52 in enumerate(current_trick52):
                    nesw_pos = cardplayer_to_nesw[(leader_i + i) % 4]
                    trick_cards_nesw[nesw_pos] = deck52.decode_card(c52)
                # Print in order starting from South (opening leader for 3N by E is S)
                winner_nesw = cardplayer_to_nesw[winner_pos]
                print(f"Trick {trick_i + 1}: {trick_cards_nesw[2]:>3} {trick_cards_nesw[3]:>3} {trick_cards_nesw[0]:>3} {trick_cards_nesw[1]:>3}  Won by {['N','E','S','W'][winner_nesw]}")

                # Update player_cards_played AFTER trick completes (following game.py pattern)
                for i, c32 in enumerate(current_trick):
                    player_cards_played[(leader_i + i) % 4].append(c32)
                for i, c52 in enumerate(current_trick52):
                    player_cards_played52[(leader_i + i) % 4].append(c52)

                # Reset PIMC/ACE trick state if enabled
                if getattr(models, 'pimc_use_declaring', False) or getattr(models, 'pimc_use_defending', False) or getattr(models, 'ace_use_declaring', False) or getattr(models, 'ace_use_defending', False):
                    for card_player in card_players:
                        if card_player.pimc:
                            card_player.pimc.reset_trick()

                # Initialize x_play for next trick (following game.py pattern)
                # Skip for the last trick (trick_i == 12) since there's no trick 13
                if trick_i < 12:
                    # Initialize hands
                    for i, c32 in enumerate(current_trick):
                        card_players[(leader_i + i) % 4].x_play[:, trick_i + 1, 0:32] = card_players[(leader_i + i) % 4].x_play[:, trick_i, 0:32]
                        card_players[(leader_i + i) % 4].x_play[:, trick_i + 1, 0 + c32] -= 1

                    # Initialize public hands
                    for i in (0, 2, 3):
                        card_players[i].x_play[:, trick_i + 1, 32:64] = card_players[1].x_play[:, trick_i + 1, 0:32]
                    card_players[1].x_play[:, trick_i + 1, 32:64] = card_players[3].x_play[:, trick_i + 1, 0:32]

                    for card_player in card_players:
                        # Initialize last trick
                        for i, c32 in enumerate(current_trick):
                            card_player.x_play[:, trick_i + 1, 64 + i * 32 + c32] = 1

                        # Initialize last trick leader
                        card_player.x_play[:, trick_i + 1, 288 + leader_i] = 1

                        # Initialize level
                        card_player.x_play[:, trick_i + 1, 292] = level

                        # Initialize strain
                        card_player.x_play[:, trick_i + 1, 293 + strain_i] = 1

                if verbose:
                    # Convert winner_pos (CardPlayer index: 0=lefty, 1=dummy, 2=righty, 3=declarer) to NESW for display
                    cardplayer_to_nesw = [(decl_i + 1) % 4, (decl_i + 2) % 4, (decl_i + 3) % 4, decl_i]
                    winner_nesw = cardplayer_to_nesw[winner_pos]
                    print(f"[Autoplay] Trick {trick_i+1}: {[deck52.decode_card(c) for c in current_trick52]} - won by {['N','E','S','W'][winner_nesw]}")

                # Setup for next trick
                trick_i += 1
                leader_i = winner_pos
                current_trick52 = []
                current_trick = []
                current_player_i = winner_pos
            else:
                current_player_i = (leader_i + len(current_trick52)) % 4

        # Final tricks count from declarer's perspective
        decl_tricks = card_players[3].n_tricks_taken

        # Calculate score
        from scoring import score as calculate_score
        score = calculate_score(contract, is_decl_vuln, decl_tricks)
        ns_score = score if decl_i in [0, 2] else -score

        # Filter out PAD_START from auction for output
        auction_output = [bid for bid in auction if bid != 'PAD_START']
        result = {
            "deal": deal_str,
            "dealer": dealer,
            "vulnerability": vuln_str,
            "auction": auction_output,
            "auction_with_explanations": bid_explanations,
            "contract": contract,
            "declarer": ['N','E','S','W'][decl_i],
            "tricks": decl_tricks,
            "score": score,
            "ns_score": ns_score,
            "play": play_cards,
            "elapsed": round(time.time() - t_start, 2)
        }

        print(f"=== END PLAY ===")
        print(f'[Autoplay] {contract} by {["N","E","S","W"][decl_i]}, {decl_tricks} tricks, score={score} - took {(time.time() - t_start):0.2f} seconds')

        # Print PBN to console for verification with game.py
        print("\n=== PBN OUTPUT (use as input to game.py) ===")
        print(f'[Event "BEN Autoplay"]')
        print(f'[Board "{board_number}"]')
        print(f'[Dealer "{dealer}"]')
        print(f'[Vulnerable "{vuln_str}"]')
        print(f'[Deal "N:{deal_str}"]')
        print(f'[Declarer "{["N","E","S","W"][decl_i]}"]')
        print(f'[Contract "{contract}"]')
        print(f'[Result "{decl_tricks}"]')
        # Auction line - format bids in groups of 4
        auction_line = ' '.join(auction_output)
        print(f'[Auction "{dealer}"]')
        print(auction_line)
        # Play line - format cards
        opening_leader_nesw = ["N","E","S","W"][(decl_i + 1) % 4]
        print(f'[Play "{opening_leader_nesw}"]')
        # Format play in groups of 4 (one trick per line)
        for i in range(0, len(play_cards), 4):
            trick_cards = play_cards[i:i+4]
            print(' '.join(trick_cards))
        print("=== END PBN ===\n")

        # Print timing summary for this request
        print(ModelTimer.get_summary())

        return jsonify(result)

    except Exception as e:
        handle_exception(e)
        error_message = "An error occurred: {}".format(str(e))
        return jsonify({"error": error_message}), 400

@app.route('/solve_board', methods=['POST'])
def solve_board():
    """
    Solve a board position using DDS SolveBoardPBN.
    Returns DD trick count for every legal play at the given position.

    JSON body:
        hands (str): PBN remaining cards (without "N:" prefix)
        trump (int): 0=S, 1=H, 2=D, 3=C, 4=NT
        first (int): 0=N, 1=E, 2=S, 3=W (who plays next)
        current_trick (list): cards already played in current trick, e.g. ["S2", "HA"]
                              Each card is suit letter + rank: S/H/D/C + 2-9/T/J/Q/K/A

    Returns:
        JSON with cards: [{suit, rank, tricks}, ...]
        tricks = number of tricks declarer's side can take with optimal play
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "JSON body required"}), 400

        hands = data.get("hands")
        trump = data.get("trump")
        first = data.get("first")
        current_trick = data.get("current_trick", [])

        if hands is None or trump is None or first is None:
            return jsonify({"error": "hands, trump, and first are required"}), 400

        if dds._fallback:
            from ddsolver import dds as dds_lib
        else:
            from ddsolver import ddss as dds_lib

        # Build dealPBN struct
        dl = dds_lib.dealPBN()
        dl.trump = trump
        dl.first = first

        # Parse current trick cards into suit/rank arrays
        rank_map = {'2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8,
                    '9': 9, 'T': 10, 'J': 11, 'Q': 12, 'K': 13, 'A': 14}
        suit_map = {'S': 0, 'H': 1, 'D': 2, 'C': 3}

        for i in range(3):
            if i < len(current_trick):
                card_str = current_trick[i]
                dl.currentTrickSuit[i] = suit_map.get(card_str[0], 0)
                dl.currentTrickRank[i] = rank_map.get(card_str[1:], 0)
            else:
                dl.currentTrickSuit[i] = 0
                dl.currentTrickRank[i] = 0

        dl.remainCards = ("N:" + hands).encode('utf-8')

        # Solve: target=-1 (max tricks), solutions=3 (all legal plays), mode=1
        # mode=1 computes scores for forced plays (mode=0 returns -2).
        # For non-forced plays: score[i] = tricks for first's side.
        # For forced plays: score[i] = tricks for the next player's side.
        # We normalize forced play scores to first's side for consistency.
        fut = dds_lib.futureTricks()
        res = dds_lib.SolveBoardPBN(dl, -1, 3, 1, ctypes.pointer(fut), 0)
        if res != 1:
            error_message = dds_lib.get_error_message(res)
            return jsonify({"error": f"DDS error: {error_message}"}), 500

        # DDS returns score[i] = tricks for the side of the NEXT player to play
        # (the player whose legal cards are being evaluated).
        # The caller (Elixir) knows who the next player is and handles conversion.
        n_in_trick = sum(1 for j in range(3) if dl.currentTrickRank[j] != 0)
        next_player_pos = (first + n_in_trick) % 4

        # Handle DDS -2 for forced plays: advance position and re-query in a loop.
        # DDS returns -2 when a player has only 1 legal card (forced play).
        # We play the forced card, advance the position, and re-query until
        # we reach a position with multiple legal plays or the hand ends.
        suit_letters = ['S', 'H', 'D', 'C']
        rank_letters = {2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8',
                        9: '9', 10: 'T', 11: 'J', 12: 'Q', 13: 'K', 14: 'A'}

        forced_score = None
        if fut.cards == 1 and fut.score[0] == -2:
            # Loop to resolve cascading forced plays
            cur_dl = dl
            cur_fut = fut
            cur_first = first
            cur_n_in_trick = n_in_trick
            cur_pbn = dl.remainCards.decode('utf-8')
            cur_next_pos = next_player_pos

            for _ in range(13):  # max 13 cards in a hand
                if cur_fut.cards != 1 or cur_fut.score[0] != -2:
                    break

                f_suit = cur_fut.suit[0]
                f_rank = cur_fut.rank[0]
                f_char = rank_letters.get(f_rank, '')

                # Remove forced card from PBN hands
                prefix = cur_pbn[:2]  # "N:"
                parts = cur_pbn[2:].split(' ')
                p_suits = parts[cur_next_pos].split('.')
                p_suits[f_suit] = p_suits[f_suit].replace(f_char, '', 1)
                parts[cur_next_pos] = '.'.join(p_suits)
                new_pbn = prefix + ' '.join(parts)

                # Build new deal with forced card played
                dl2 = dds_lib.dealPBN()
                dl2.trump = trump
                dl2.remainCards = new_pbn.encode('utf-8')

                if cur_n_in_trick < 3:
                    # Add forced card to current trick (doesn't complete it)
                    dl2.first = cur_first
                    for j in range(3):
                        dl2.currentTrickSuit[j] = cur_dl.currentTrickSuit[j]
                        dl2.currentTrickRank[j] = cur_dl.currentTrickRank[j]
                    dl2.currentTrickSuit[cur_n_in_trick] = f_suit
                    dl2.currentTrickRank[cur_n_in_trick] = f_rank
                    new_n_in_trick = cur_n_in_trick + 1
                else:
                    # n_in_trick == 3: forced card is 4th, trick completes.
                    # Determine the trick winner using deck52.get_trick_winner_i.
                    # Convert DDS suit/rank to card52: suit*13 + (14-rank)
                    trick52 = [
                        cur_dl.currentTrickSuit[0] * 13 + (14 - cur_dl.currentTrickRank[0]),
                        cur_dl.currentTrickSuit[1] * 13 + (14 - cur_dl.currentTrickRank[1]),
                        cur_dl.currentTrickSuit[2] * 13 + (14 - cur_dl.currentTrickRank[2]),
                        f_suit * 13 + (14 - f_rank),
                    ]
                    winner_offset = deck52.get_trick_winner_i(trick52, trump)
                    dl2.first = (cur_first + winner_offset) % 4
                    for j in range(3):
                        dl2.currentTrickSuit[j] = 0
                        dl2.currentTrickRank[j] = 0
                    new_n_in_trick = 0

                # Re-query with solutions=1
                fut2 = dds_lib.futureTricks()
                res2 = dds_lib.SolveBoardPBN(dl2, -1, 1, 1, ctypes.pointer(fut2), 0)
                if res2 != 1 or fut2.cards == 0:
                    break  # DDS error, fall back to -2

                if fut2.score[0] != -2:
                    # Resolved! Convert back to original next player's perspective.
                    # fut2 returns tricks for the resolved next player's side.
                    resolved_next = (dl2.first + new_n_in_trick) % 4
                    resolved_score = fut2.score[0]

                    all_remaining = sum(len(h.replace('.', '')) for h in parts)
                    rem_tricks = (all_remaining + new_n_in_trick) // 4

                    if (resolved_next % 2) == (next_player_pos % 2):
                        forced_score = resolved_score
                    else:
                        forced_score = rem_tricks - resolved_score
                    break

                # Still -2: advance to next forced play
                cur_dl = dl2
                cur_fut = fut2
                cur_first = dl2.first
                cur_n_in_trick = new_n_in_trick
                cur_pbn = new_pbn
                cur_next_pos = (cur_first + cur_n_in_trick) % 4

        # Extract results — score is from next player's side perspective
        cards = []
        for i in range(fut.cards):
            score = fut.score[i]
            if score == -2 and forced_score is not None:
                score = forced_score
            cards.append({
                "suit": suit_letters[fut.suit[i]],
                "rank": rank_letters.get(fut.rank[i], str(fut.rank[i])),
                "tricks": score,
                "equals": fut.equals[i],
                "next_player": next_player_pos
            })

        return jsonify({"cards": cards})

    except Exception as e:
        handle_exception(e)
        return jsonify({"error": str(e)}), 400


@app.route('/robots.txt')
def robots_txt():
    content = "User-agent: *\nDisallow: /"
    return Response(content, mimetype='text/plain')

if __name__ == "__main__":
    print(Back.BLACK)
    try:
        # Run the Flask app with gevent server
        http_server = WSGIServer((host, port), app)
        http_server.spawn = 4 #Create 4 Workers
        http_server.connection_timeout = 120  # Set timeout to 120 seconds
        http_server.serve_forever()
    finally:
        print(Style.RESET_ALL)        