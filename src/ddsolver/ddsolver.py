import sys
import os
import json
import time
import ctypes
import subprocess
from typing import Dict, List
from collections import Counter
from objects import Card
from ddsolver import dds
from colorama import Fore, Back, Style, init
from nn.timing import ModelTimer
from ddsolver.ddsrecorder import DDSRecorder

_DDS_SUBPROCESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dds_subprocess.py')
_DDS_USE_SUBPROCESS = sys.platform == 'darwin'  # Only needed on macOS where legacy libdds crashes

init()


def _choose_bsolver():
    """Return the bridge-solver library path when enabled/available, else None (legacy libdds).

    BEN_DDS=bsolver|bridge-solver forces bridge-solver (error if missing).
    BEN_DDS=dds|dds3|libdds forces legacy libdds.
    Default: use bridge-solver whenever bin/bsolver/<platform>-<arch>/<lib> exists.
    """
    forced = os.getenv("BEN_DDS", "").strip().lower()
    if forced in ("dds", "dds3", "libdds"):
        return None
    if forced and forced not in ("bsolver", "bridge-solver"):
        raise ImportError(f"BEN_DDS={forced!r}: use 'bsolver' or 'dds'")
    try:
        from ddsolver.bsolver import find_library
        path = find_library()
    except Exception:
        path = None
    if forced in ("bsolver", "bridge-solver") and path is None:
        raise ImportError(
            "BEN_DDS=bsolver, but no bridge-solver library was found under bin/bsolver/ "
            "(or set BEN_BSOLVER_LIB)"
        )
    return path


class DDSolver:

    # Default for dds_mode changed to 1
    # Transport table will be reused if same trump suit and the same or nearly the same cards distribution, deal.first can be different.
    # Always search to find the score. Even when the hand to play has only one card, with possible equivalents, to play.
    # If zero, we not always find the score
    # If 2 transport tables ignore trump

    def __init__(self, dds_mode=1, max_threads=0, verbose=False):
        self.max_threads = max_threads
        self.dds_mode = dds_mode
        self._bs = None

        bs_path = _choose_bsolver()
        if bs_path is not None:
            from ddsolver.bsolver import BridgeSolver
            threads = max_threads if (max_threads and max_threads > 0) else (os.cpu_count() or 4)
            self._bs = BridgeSolver(bs_path, threads)
        else:
            # The number of threads is automatically configured by DDS on Windows,
            # taking into account the number of processor cores and available memory.
            # On Linux/Mac, SetMaxThreads should always be called (0 = auto-configure).
            dds.SetMaxThreads(max_threads)

        if verbose:
            sys.stderr.write(f"DDSolver being loaded version {self.version()} - dds mode {dds_mode} - max threads {max_threads}\n")
        # No-op unless --ddsrecord / BEN_DDS_RECORD asked for a recording. If the
        # entry point already opened one, this just labels it with the DDS build
        # actually in use. See ddsrecorder.py / ddsreplay.py.
        DDSRecorder.configure(dds_version=self.version(), dds_mode=dds_mode,
                              threads=max_threads)

    def version(self):
        if self._bs is not None:
            return f"bridge-solver ({os.path.basename(self._bs.path)})"
        return dds.library_version()
    
    def calculatepar(self, hand, vuln, print_result=True):
        with ModelTimer.time_call('dds_par'):
            t0 = time.perf_counter()
            result = self._calculatepar_impl(hand, vuln, print_result)
            if DDSRecorder.enabled:
                DDSRecorder.record_par(hand, vuln, result,
                                       (time.perf_counter() - t0) * 1000)
            return result

    def _calculatepar_impl(self, hand, vuln, print_result=True):
        # vulnerable
        # 0: None 1: Both 2: NS 3: EW
        v = 0
        if vuln[0]: v = 2
        if vuln[1]: v = 3
        if vuln[0] and vuln[1]: v = 1

        if self._bs is not None:
            scores = self._bs.par("N:" + hand, v)
            if print_result:
                print("NS score: {}".format(scores[0]))
                print("EW score: {}".format(scores[1]))
            return int(scores[0].split()[1])

        tableDealPBN = dds.ddTableDealPBN()
        table = dds.ddTableResults()
        myTable = ctypes.pointer(table)

        line = ctypes.create_string_buffer(80)

        # Need dealer
        tableDealPBN.cards = ("N:"+hand).encode('utf-8')

        res = dds.CalcDDtablePBN(tableDealPBN, myTable)

        if res != 1:
            error_message = dds.get_error_message(res)
            sys.stderr.write(f"Error Code: {res}, Error Message: {error_message}, Hand {hand.encode('utf-8')}\n")
            raise Exception(error_message)

        pres = dds.parResults()

        res = dds.Par(myTable, pres, v)

        if res != 1:
            error_message = dds.get_error_message(res)
            sys.stderr.write(f"{Fore.RED}Error Code: {res}, Error Message: {error_message} {hand.encode('utf-8')}{Style.RESET_ALL}")
            return None

        par = ctypes.pointer(pres)

        if print_result:
            print("NS score: {}".format(par.contents.parScore[0].value.decode('utf-8')))
            print("EW score: {}".format(par.contents.parScore[1].value.decode('utf-8')))
            #print("NS list : {}".format(par.contents.parContractsString[0].value.decode('utf-8')))
            #print("EW list : {}\n".format(par.contents.parContractsString[1].value.decode('utf-8')))
        par = par.contents.parScore[0].value.decode('utf-8')
        ns_score = par.split()[1]
        return int(ns_score)
    
        
    # Solutions
    #1	Find the maximum number of tricks for the side to play.  Return only one of the optimum cards and its score.
    #2	Find the maximum number of tricks for the side to play.  Return all optimum cards and their scores.
    #3	Return all cards that can be legally played, with their scores in descending order.

    @staticmethod
    def _trick_number(hands_pbn, current_trick):
        """Derive trick number (1-13) from remaining cards in PBN hand."""
        pbn = hands_pbn[0]
        if ':' in pbn:
            pbn = pbn.split(':', 1)[1]
        remaining = sum(1 for c in pbn if c not in '. ')
        return (52 - remaining - len(current_trick)) // 4 + 1

    def solve(self, strain_i, leader_i, current_trick, hands_pbn, solutions, purpose="", leads=None):
        """Solve a batch of sampled hands with double-dummy.

        leads (cards52) compares opening leads: hands_pbn[i] is solved after the lead of
        leads[i % len(leads)], and current_trick is empty. One batch for all leads is faster
        than one per lead, as the threads wait for the last deal of a batch only once.

        purpose is a short tag describing *why* DDS was invoked (e.g. "play",
        "claimcheck", "lead", "bid"). It is folded into the timing label so the
        MODEL TIMING SUMMARY separates, say, card-play evaluations from claim
        checks at the same trick instead of lumping them into one opaque count.
        """
        trick = self._trick_number(hands_pbn, leads[:1] if leads else current_trick)
        label = f'dds_solve_t{trick:02d}_{purpose}' if purpose else f'dds_solve_t{trick:02d}'
        with ModelTimer.time_call(label, items=len(hands_pbn)):
            t0 = time.perf_counter()
            results = self.solve_helper(strain_i, leader_i, current_trick, hands_pbn, solutions, leads=leads)
            elapsed_ms = (time.perf_counter() - t0) * 1000

        if DDSRecorder.enabled:
            DDSRecorder.record_solve(strain_i, leader_i, current_trick, hands_pbn,
                                     solutions, purpose, trick, results, elapsed_ms, leads=leads)

        return results

    _VALID_CARDS = set('AKQJT98765432')

    @staticmethod
    def _validate_pbn(pbn_str):
        """Validate PBN deal for DDS: 4 hands, 4 suits each, valid cards,
        no duplicate cards, and all hands have consistent card counts.
        Returns (True, None) or (False, reason)."""
        pbn = pbn_str
        if ':' in pbn:
            pbn = pbn.split(':', 1)[1]
        hands = pbn.strip().split(' ')
        if len(hands) != 4:
            return False, f"hands={len(hands)}"

        all_cards = set()
        hand_counts = []
        suit_totals = [0, 0, 0, 0]
        for hand_idx, hand in enumerate(hands):
            suits = hand.split('.')
            if len(suits) != 4:
                return False, f"hand[{hand_idx}] suits={len(suits)}"
            count = 0
            for suit_idx, suit_cards in enumerate(suits):
                for c in suit_cards:
                    if c not in DDSolver._VALID_CARDS:
                        return False, f"hand[{hand_idx}] bad card '{c}'"
                    card_key = (suit_idx, c)
                    if card_key in all_cards:
                        return False, f"dup {c} suit {suit_idx}"
                    all_cards.add(card_key)
                    count += 1
                suit_totals[suit_idx] += len(suit_cards)
            hand_counts.append(count)

        if not all_cards:
            return False, "empty"
        # DDS requires hands to be consistent: all equal (start of trick)
        # or differing by at most 1 (mid-trick, some players already played).
        min_c, max_c = min(hand_counts), max(hand_counts)
        if max_c - min_c > 1:
            return False, f"counts={hand_counts}"
        # Each suit should have at most 13 cards total
        for i, st in enumerate(suit_totals):
            if st > 13:
                return False, f"suit[{i}] total={st}"
        return True, None

    def solve_helper(self, strain_i, leader_i, current_trick, hands_pbn, solutions, leads=None):
        if self._bs is not None:
            return self._solve_bsolver(strain_i, leader_i, current_trick, hands_pbn, solutions, leads=leads)

        # DDS's batch API takes at most MAXNOOFBOARDS deals per call: chunk the
        # batch and merge. Keep leads of one layout aligned on chunk boundaries.
        step = dds.MAXNOOFBOARDS - (dds.MAXNOOFBOARDS % len(leads)) if leads else dds.MAXNOOFBOARDS
        results = self._solve_chunk(strain_i, leader_i, current_trick, hands_pbn[:step], solutions, leads=leads)
        i = step
        while i < len(hands_pbn):
            more_results = self._solve_chunk(strain_i, leader_i, current_trick, hands_pbn[i:i+step], solutions, leads=leads)

            for card, values in more_results.items():
                results[card] = results[card] + values

            i += step

        return results

    def _solve_bsolver(self, strain_i, leader_i, current_trick, hands_pbn, solutions, leads=None):
        card_rank = [0x4000, 0x2000, 0x1000, 0x0800, 0x0400, 0x0200, 0x0100, 0x0080, 0x0040, 0x0020, 0x0010, 0x0008, 0x0004]

        valid_hands = []
        valid_leads_idx = []
        for idx, h in enumerate(hands_pbn):
            ok, reason = self._validate_pbn(h)
            if ok:
                valid_hands.append(h)
                valid_leads_idx.append(idx)
            elif len(valid_hands) == 0 and idx - len(valid_hands) < 5:
                sys.stderr.write(f"PBN rejected ({reason}): {h[:100]}\n")
                sys.stderr.flush()
        if not valid_hands:
            print(f"{Fore.RED}All {len(hands_pbn)} PBN deals invalid, skipping DDS solve{Style.RESET_ALL}")
            return {}
        if len(valid_hands) < len(hands_pbn):
            print(f"{Fore.YELLOW}Filtered {len(hands_pbn) - len(valid_hands)} invalid PBN deals{Style.RESET_ALL}")

        trump = (strain_i - 1) % 5
        trick_suit = [0, 0, 0]
        trick_rank = [0, 0, 0]
        for i in range(min(3, len(current_trick))):
            trick_suit[i] = current_trick[i] // 13
            trick_rank[i] = 14 - current_trick[i] % 13

        lead_pairs = None
        if leads:
            if len(valid_hands) == len(hands_pbn):
                lead_pairs = [(c // 13, 14 - c % 13) for c in leads]
            else:
                lead_pairs = [(leads[idx % len(leads)] // 13, 14 - leads[idx % len(leads)] % 13) for idx in valid_leads_idx]

        solved_list = self._bs.solve_boards(
            valid_hands, trump, leader_i, trick_suit, trick_rank, solutions, self.dds_mode, leads=lead_pairs
        )

        if solutions == 1:
            card_results = {"max": [], "min": []}
            for ft in solved_list:
                scores = ft["score"]
                card_results["max"].append(scores[0])
                card_results["min"].append(scores[ft["cards"] - 1])
            return card_results

        card_results = {}
        for ft in solved_list:
            for i in range(ft["cards"]):
                suit_i = ft["suit"][i]
                card = suit_i * 13 + 14 - ft["rank"][i]
                score = ft["score"][i]
                if card not in card_results:
                    card_results[card] = []
                card_results[card].append(score)
                eq_cards_encoded = ft["equals"][i]
                if eq_cards_encoded:
                    for k, rank_code in enumerate(card_rank):
                        if rank_code & eq_cards_encoded:
                            eq_card = suit_i * 13 + k
                            if eq_card not in card_results:
                                card_results[eq_card] = []
                            card_results[eq_card].append(score)
        return card_results

    def _solve_chunk(self, strain_i, leader_i, current_trick, hands_pbn, solutions, leads=None):
        card_rank = [0x4000, 0x2000, 0x1000, 0x0800, 0x0400, 0x0200, 0x0100, 0x0080, 0x0040, 0x0020, 0x0010, 0x0008, 0x0004]

        # Filter out invalid PBN deals to prevent DDS crash (C library aborts on bad input)
        valid_hands = []
        valid_idx = []
        for idx, h in enumerate(hands_pbn):
            ok, reason = self._validate_pbn(h)
            if ok:
                valid_hands.append(h)
                valid_idx.append(idx)
            elif len(valid_hands) == 0 and len(hands_pbn) - len(valid_hands) <= 5:
                # Log first few rejected PBNs for debugging
                sys.stderr.write(f"PBN rejected ({reason}): {h[:100]}\n")
                sys.stderr.flush()
        if not valid_hands:
            print(f"{Fore.RED}All {len(hands_pbn)} PBN deals invalid, skipping DDS solve{Style.RESET_ALL}")
            return {}
        if len(valid_hands) < len(hands_pbn):
            print(f"{Fore.YELLOW}Filtered {len(hands_pbn) - len(valid_hands)} invalid PBN deals{Style.RESET_ALL}")
        hands_pbn = valid_hands

        # Allocate per-call structures to avoid race conditions with concurrent API workers
        bo = dds.boardsPBN()
        solved = dds.solvedBoards()

        bo.noOfBoards = min(dds.MAXNOOFBOARDS, len(hands_pbn))

        for handno in range(bo.noOfBoards):
            bo.deals[handno].trump = (strain_i - 1) % 5
            bo.deals[handno].first = leader_i

            if leads:
                lead_c = leads[valid_idx[handno] % len(leads)]
                bo.deals[handno].currentTrickSuit[0] = lead_c // 13
                bo.deals[handno].currentTrickRank[0] = 14 - lead_c % 13
                bo.deals[handno].currentTrickSuit[1] = 0
                bo.deals[handno].currentTrickRank[1] = 0
                bo.deals[handno].currentTrickSuit[2] = 0
                bo.deals[handno].currentTrickRank[2] = 0
            else:
                for i in range(3):
                    bo.deals[handno].currentTrickSuit[i] = 0
                    bo.deals[handno].currentTrickRank[i] = 0
                    if i < len(current_trick):
                        bo.deals[handno].currentTrickSuit[i] = current_trick[i] // 13
                        bo.deals[handno].currentTrickRank[i] = 14 - current_trick[i] % 13

            bo.deals[handno].remainCards = hands_pbn[handno].encode('utf-8')

            bo.target[handno] = -1
            # Return all cards that can be legally played, with their scores in descending order.
            bo.solutions[handno] = solutions
            bo.mode[handno] = self.dds_mode

        if _DDS_USE_SUBPROCESS:
            # Run DDS in subprocess to isolate crashes on macOS
            sub_data = {
                'noOfBoards': bo.noOfBoards,
                'deals': []
            }
            for handno in range(bo.noOfBoards):
                sub_data['deals'].append({
                    'trump': bo.deals[handno].trump,
                    'first': bo.deals[handno].first,
                    'currentTrickSuit': [bo.deals[handno].currentTrickSuit[i] for i in range(3)],
                    'currentTrickRank': [bo.deals[handno].currentTrickRank[i] for i in range(3)],
                    'remainCards': hands_pbn[handno],
                    'target': bo.target[handno],
                    'solutions': bo.solutions[handno],
                    'mode': bo.mode[handno]
                })

            try:
                proc = subprocess.run(
                    [sys.executable, _DDS_SUBPROCESS],
                    input=json.dumps(sub_data),
                    capture_output=True, text=True, timeout=30
                )
            except subprocess.TimeoutExpired:
                print(f"{Fore.RED}DDS subprocess timed out{Style.RESET_ALL}")
                return None

            if proc.returncode != 0:
                stderr_msg = proc.stderr.strip()[:200] if proc.stderr else ""
                print(f"{Fore.RED}DDS subprocess crashed (rc={proc.returncode}), pbn[0]={hands_pbn[0][:80]}{Style.RESET_ALL}")
                if stderr_msg:
                    print(f"{Fore.RED}DDS stderr: {stderr_msg}{Style.RESET_ALL}")
                return None

            try:
                result = json.loads(proc.stdout)
            except (json.JSONDecodeError, ValueError):
                print(f"{Fore.RED}DDS subprocess bad output: {proc.stdout[:200]}{Style.RESET_ALL}")
                return None

            if result.get('error'):
                print(f"{Fore.RED}DDS Error: {result.get('code')} {result.get('message')} {hands_pbn[0][:60]}{Style.RESET_ALL}")
                return None

            if result['type'] == 'solutions1':
                card_results = {'max': result['max'], 'min': result['min']}
            else:
                card_results = {}
                for handno, board_cards in enumerate(result['boards']):
                    for card_data in board_cards:
                        suit_i = card_data['suit']
                        card = suit_i * 13 + 14 - card_data['rank']
                        if card not in card_results:
                            card_results[card] = []
                        card_results[card].append(card_data['score'])
                        eq_cards_encoded = card_data['equals']
                        for k, rank_code in enumerate(card_rank):
                            if rank_code & eq_cards_encoded > 0:
                                eq_card = suit_i * 13 + k
                                if eq_card not in card_results:
                                    card_results[eq_card] = []
                                card_results[eq_card].append(card_data['score'])
            return card_results

        res = dds.solve_all_boards(ctypes.pointer(bo), ctypes.pointer(solved), self.max_threads)
        if res != 1:
            error_message = dds.get_error_message(res)
            print(f"{Fore.RED}Error Code: {res}, Error Message: {error_message} {hands_pbn[0].encode('utf-8')} {current_trick} {leader_i}{Style.RESET_ALL}")
            return None

        if solutions == 1:
            # Just return the maximum number of the side to play for each sample
            card_results = {}
            card_results["max"] = []
            card_results["min"] = []
            for handno in range(bo.noOfBoards):
                fut = ctypes.pointer(solved.solvedBoards[handno])
                suit_i = fut.contents.suit[0]
                card = suit_i * 13 + 14 - fut.contents.rank[0]
                card_results["max"].append(fut.contents.score[0])
                card_results["min"].append(fut.contents.score[fut.contents.cards-1])

        else:
            card_results = {}
            for handno in range(bo.noOfBoards):
                fut = ctypes.pointer(solved.solvedBoards[handno])
                for i in range(fut.contents.cards):
                    suit_i = fut.contents.suit[i]
                    card = suit_i * 13 + 14 - fut.contents.rank[i]
                    if card not in card_results:
                        card_results[card] = []
                    card_results[card].append(fut.contents.score[i])
                    eq_cards_encoded = fut.contents.equals[i]
                    for k, rank_code in enumerate(card_rank):
                        if rank_code & eq_cards_encoded > 0:
                            eq_card = suit_i * 13 + k
                            if eq_card not in card_results:
                                card_results[eq_card] = []
                            card_results[eq_card].append(fut.contents.score[i])

        return card_results


    def expected_tricks_dds(self, card_results):
        return {card:round((sum(values)/len(values)),2) for card, values in card_results.items()}

    def expected_tricks_dds_probability(self, card_results, probabilities_list : List[float]):
        # Convert to plain Python list to avoid numpy scalar overhead
        probs = [float(p) for p in probabilities_list]
        return {card: round(sum(p*res for p, res in zip(probs, result_list)),2) for card, result_list in card_results.items()}

    def p_made_target(self, tricks_needed):

        def fun(card_results):
            return {card:round(sum(1 for x in values if x >= tricks_needed)/len(values),3) for card, values in card_results.items()}
        return fun

    def print_dd_results(self, dd_solved, print_result=True, xcards=False):
        print("DD Result\n".join(
            f"{Card.from_code(int(k))}: [{', '.join(f'{x:>2}' for x in v[:20])}{' ]' if len(v) <= 20 else ' ...]'}"
            for k, v in dd_solved.items()
        ))

        # Create a new dictionary to store sorted counts for each key
        sorted_counts_dict = {}

        # Loop through the dictionary and process each key-value pair
        for key, array in dd_solved.items():
            # Use Counter to count the occurrences of each element
            element_count = Counter(array)
            
            # Sort the counts by frequency in descending order
            sorted_counts = sorted(element_count.items(), key=lambda x: x[1], reverse=True)
            
            # Store the sorted result in the new dictionary
            sorted_counts_dict[key] = sorted_counts

        # Print the sorted counts for each key
        for key, sorted_counts in sorted_counts_dict.items():
            print(f"Sorted counts for {Card.from_code(int(key), xcards)} DD:")
            for value, count in sorted_counts:
                print(f"  Tricks: {value}, Count: {count}")
