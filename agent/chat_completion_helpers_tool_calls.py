"""Streamed tool-call delta assembly for the chat-completions stream (and Relay's accumulator)."""

from dataclasses import dataclass, field as dataclass_field
import json
from typing import Any, Optional

from agent.reasoning_carriers import field


@dataclass
class _Provisional:
    fresh_id: str
    prev_id: str
    moved_indices: list[int] = dataclass_field(default_factory=list)
    prev_sig: Any = None
    prev_extra: Any = None
    moved_sig: Any = None
    moved_extra: Any = None
    orig_continued: bool = False

_JSON_WS = " \t\r\n"
_JSON_ESCAPES = ('"', "\\", "/", "b", "f", "n", "r", "t", "u")
_HEX_DIGITS = "0123456789abcdefABCDEF"


def _is_standalone_json_object(text: str) -> bool:
    stripped = text.lstrip(_JSON_WS)
    if not stripped.startswith("{"):
        return False
    try:
        return isinstance(json.loads(stripped), dict)
    except ValueError:
        return False


def _step_json_string(ch: str, escaped: bool, u_rem: int) -> tuple[bool, bool, bool, int]:
    """Advance JSON string state by one character; returns ``(valid, in_string, escaped, u_rem)``."""
    if u_rem:
        return (ch in _HEX_DIGITS), True, False, (u_rem - 1 if ch in _HEX_DIGITS else 0)
    if escaped:
        return (ch in _JSON_ESCAPES), True, False, (4 if ch == "u" else 0)
    if ch == "\\":
        return True, True, True, 0
    if ch == '"':
        return True, False, False, 0
    return (ord(ch) >= 0x20), True, False, 0


def _json_token_allowed(ch: str, last_sig: str, stack: list[str], started: bool) -> bool:
    """Whether non-whitespace JSON token ``ch`` outside a string can legally follow ``last_sig``."""
    if started and not stack:
        return False
    if last_sig == '"' and ch not in (":", ",", "}", "]"):
        return False
    if last_sig == "{" and ch not in ('"', "}"):
        return False
    if last_sig in ("}", "]") and ch not in (",", "}", "]"):
        return False
    if last_sig == "," and stack and stack[-1] == "{" and ch not in ('"', "}"):
        return False
    if ch in ("{", "[") and started:
        return last_sig in (":", "[") or (last_sig == "," and bool(stack) and stack[-1] == "[")
    return True


def _scan_json_state(
    text: str,
    containers: list[str],
    in_string: bool = False,
    escaped: bool = False,
    u_rem: int = 0,
    started: bool = False,
    last_sig: str = "",
) -> tuple[bool, bool, int, bool, str]:
    """Scan ``text`` for structural JSON container/string state (mutates ``containers`` in O(1)/char)."""
    for ch in text:
        if in_string:
            _, in_string, escaped, u_rem = _step_json_string(ch, escaped, u_rem)
            if not in_string:
                last_sig = '"'
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            containers.append(ch)
            started = True
            last_sig = ch
        elif ch in "}]":
            if containers:
                containers.pop()
            last_sig = ch
        elif ch not in _JSON_WS:
            last_sig = ch
    return in_string, escaped, u_rem, started, last_sig


class _ToolCallAccumulator:
    """Assemble streamed tool-call deltas into complete ``tool_calls`` entries
    (``acc``: slot index -> entry dict). Ollama-compatible endpoints reuse index 0
    for every call in a parallel batch, distinguishing them only by id, so a new
    id at an already-seen raw index is redirected to a fresh slot."""

    def __init__(self):
        self.acc: dict = {}
        self._notified: set = set()
        self._active_slot_by_idx: dict = {}  # raw_index -> current slot in acc
        self._slots_by_id: dict[str, set[int]] = {}  # non-empty id -> slots carrying it
        # Provisional fresh-ID object attachment on a lone nonzero slot so a later
        # contradicting name or slot fragment can unwind only its fragments back to slot 0.
        self._provisional: dict[int, _Provisional] = {}
        # Argument deltas are collected per slot and joined once in ``materialize`` —
        # ``+=`` per chunk rebuilds the whole string every delta (quadratic on big args).
        self._argument_parts: dict[int, list[str]] = {}
        # slot -> (parts scanned, containers, in_string, escaped, u_rem, started, last_sig); see ``_scan_arguments``.
        self._arg_scan: dict[int, tuple[int, list[str], bool, bool, int, bool, str]] = {}

    def materialize(self) -> dict:
        """Join buffered argument deltas into each entry's ``arguments``; idempotent. Returns ``acc``."""
        for idx, parts in self._argument_parts.items():
            self.acc[idx]["function"]["arguments"] = "".join(parts)
        return self.acc

    def _starts_new_call(self, tc_delta, slot: int) -> bool:
        """Whether a fresh id at a reused raw index opens a new call (Ollama parallel batch) or
        continues the current one. LM Studio and Kimi send a fresh id on every argument fragment
        with no name, and some MiniMax routes resend the same name on each fragment too: only a
        named delta can start a call, and a same-name one only once the current call's arguments
        have closed (two parallel calls of one tool must still split)."""
        name = getattr(getattr(tc_delta, "function", None), "name", None)
        if not name:
            return False
        if name != self.acc.get(slot, {}).get("function", {}).get("name"):
            return True
        return self._arguments_closed(slot)

    def _scan_arguments(self, slot: int) -> tuple[list[str], bool, bool, int, bool, str]:
        """Incrementally scan argument fragments for structural balance (linear per call)."""
        parts = self._argument_parts.get(slot, [])
        state = self._arg_scan.get(slot)
        if state is None:
            done, containers, in_string, escaped, u_rem, started, last_sig = 0, [], False, False, 0, False, ""
        else:
            done, containers, in_string, escaped, u_rem, started, last_sig = state
        if done < len(parts):
            in_string, escaped, u_rem, started, last_sig = _scan_json_state(
                "".join(parts[done:]), containers, in_string, escaped, u_rem, started, last_sig,
            )
            self._arg_scan[slot] = (len(parts), containers, in_string, escaped, u_rem, started, last_sig)
        return containers, in_string, escaped, u_rem, started, last_sig

    def _arguments_closed(self, slot: int) -> bool:
        """Structural completion (brackets balanced outside strings), not strict JSON validity."""
        containers, in_string, _, _, started, _ = self._scan_arguments(slot)
        return started and not containers and not in_string

    def _arguments_open(self, slot: int) -> bool:
        """Whether argument JSON has started on ``slot`` and is still structurally open."""
        containers, in_string, _, _, started, _ = self._scan_arguments(slot)
        return started and (bool(containers) or in_string)

    def _can_continue_arguments(self, slot: int, delta_args: str) -> bool:
        """Whether ``delta_args`` is structurally compatible with ``slot``'s accumulated JSON prefix."""
        containers, in_string, escaped, u_rem, started, last_sig = self._scan_arguments(slot)
        if not in_string and not delta_args.strip(_JSON_WS):
            return True
        if started and not containers and not in_string:
            return False
        stack = list(containers)
        for ch in delta_args:
            if in_string:
                valid, in_string, escaped, u_rem = _step_json_string(ch, escaped, u_rem)
                if not valid:
                    return False
                if not in_string:
                    last_sig = '"'
                continue
            if ch in _JSON_WS:
                continue
            if not _json_token_allowed(ch, last_sig, stack, started):
                return False
            if ch in ("{", "["):
                stack.append(ch)
                started, last_sig = True, ch
            elif ch == '"':
                in_string = True
            elif ch in ("}", "]"):
                if not stack:
                    return False
                stack.pop()
                last_sig = ch
            else:
                last_sig = ch
        return True

    def _continues_slot(self, tc_delta, slot: int, *, allow_completed_ws: bool = False) -> bool:
        """Whether ``tc_delta`` continues an existing slot rather than opening a new call."""
        tc_fn = getattr(tc_delta, "function", None)
        delta_name = getattr(tc_fn, "name", None)
        delta_args = getattr(tc_fn, "arguments", None)
        if delta_args and not self._can_continue_arguments(slot, delta_args):
            return False
        if (
            allow_completed_ws
            and not (delta_args or "").strip(_JSON_WS)
            and delta_name == self.acc[slot]["function"]["name"]
            and self._arguments_closed(slot)
        ):
            return True
        return not self.acc[slot]["function"]["name"] or not self._starts_new_call(tc_delta, slot)

    def _indexless_slot(self, tc_delta, tc_id: Optional[str]) -> Optional[int]:
        """Resolve an indexless delta by unique ID first, then lone active nonzero stream."""
        if tc_id and (matches := self._slots_by_id.get(tc_id)):
            # A duplicate or rejected historical ID match must never fall through
            # to lone-nonzero inference against an unrelated open slot.
            if len(matches) != 1:
                return None
            slot = next(iter(matches))
            return slot if self._continues_slot(tc_delta, slot, allow_completed_ws=True) else None
        if len(self._active_slot_by_idx) != 1:
            return None
        only_index, slot = next(iter(self._active_slot_by_idx.items()))
        if only_index == 0:
            return None
        tc_fn = getattr(tc_delta, "function", None)
        delta_name = getattr(tc_fn, "name", None)
        delta_args = getattr(tc_fn, "arguments", None)
        # Once a lone nonzero slot already has a name, an indexless delta without a matching
        # unique ID may only continue while that slot's arguments are structurally open —
        # never before arguments start or after they close.
        if self.acc[slot]["function"]["name"] and not self._arguments_open(slot):
            return None
        _, in_string, _, _, _, _ = self._scan_arguments(slot)
        stripped = (delta_args or "").lstrip(_JSON_WS)
        # Inside an open string, a bare '{' prefix (without escaped JSON quotes) or pure
        # whitespace is indistinguishable from a new call's JSON object and stays on slot 0.
        # Likewise, an ID-less empty/whitespace header carrying a tool name against an
        # already-named slot opens a new call instead of being swallowed into the existing slot.
        if (delta_name and self.acc[slot]["function"]["name"] and not stripped) or (
            in_string and delta_args and (
                not stripped or (stripped.startswith("{") and '\\"' not in stripped)
            )
        ):
            return None
        if tc_id:
            # Every truthy tc_id here is unseen: it may continue the lone nonzero slot
            # only as a non-whitespace, structurally compatible unnamed argument fragment
            # (LM Studio / Kimi rotating IDs) while that slot's arguments are open.
            if (
                delta_name
                or not delta_args
                or not stripped
                or not self._arguments_open(slot)
                or not self._can_continue_arguments(slot, delta_args)
            ):
                return None
            return slot
        # An ID-less delta may supply a late first name or continue structurally compatible open arguments.
        return slot if self._continues_slot(tc_delta, slot) else None

    def _slot_for_raw_idx(self, raw_idx: int) -> int:
        """Return the active slot for *raw_idx*, allocating a fresh slot if *raw_idx* collides with a synthetic slot."""
        if raw_idx in self._active_slot_by_idx:
            return self._active_slot_by_idx[raw_idx]
        slot = raw_idx if raw_idx not in self.acc else max(self.acc, default=-1) + 1
        self._active_slot_by_idx[raw_idx] = slot
        return slot

    def _slot_for_delta(self, tc_delta, tc_id: Optional[str]) -> int:
        raw_idx = getattr(tc_delta, "index", None)
        if raw_idx is None:
            inferred = self._indexless_slot(tc_delta, tc_id)
            if inferred is not None:
                return inferred
            raw_idx = 0

        slot = self._slot_for_raw_idx(raw_idx)
        previous_id = self.acc[slot]["id"] if slot in self.acc else ""
        if tc_id and previous_id and tc_id != previous_id:
            matches = self._slots_by_id.get(tc_id)
            if matches and len(matches) == 1:
                match_slot = next(iter(matches))
                tc_fn = getattr(tc_delta, "function", None)
                d_name = getattr(tc_fn, "name", None)
                d_args = getattr(tc_fn, "arguments", None)
                if (
                    match_slot != slot
                    and self._continues_slot(tc_delta, match_slot)
                    and not (d_name and d_args and _is_standalone_json_object(d_args))
                ):
                    return match_slot
            if self._starts_new_call(tc_delta, slot):
                slot = max(self.acc, default=-1) + 1
                self._active_slot_by_idx[raw_idx] = slot
        return slot

    def _rebind_id(self, slot: int, new_id: str) -> None:
        entry = self.acc[slot]
        old_id = entry["id"]
        if new_id == old_id:
            return
        if old_id:
            old_slots = self._slots_by_id[old_id]
            old_slots.discard(slot)
            if not old_slots:
                del self._slots_by_id[old_id]
        entry["id"] = new_id
        if new_id:
            self._slots_by_id.setdefault(new_id, set()).add(slot)

    def _unwind_provisional(self, slot: int, target_raw_idx: int = 0) -> None:
        """Move a contradicted provisional fresh-ID object off ``slot`` onto ``target_raw_idx``."""
        prov = self._provisional.pop(slot)
        moved_set = set(prov.moved_indices)
        parts = self._argument_parts[slot]
        moved = [p for i, p in enumerate(parts) if i in moved_set]
        self._argument_parts[slot] = [p for i, p in enumerate(parts) if i not in moved_set]
        self._arg_scan.pop(slot, None)
        self._rebind_id(slot, prov.prev_id)
        if prov.prev_sig is None:
            self.acc[slot].pop("thought_signature", None)
        else:
            self.acc[slot]["thought_signature"] = prov.prev_sig
        self.acc[slot]["extra_content"] = prov.prev_extra
        dest = self._slot_for_raw_idx(target_raw_idx)
        if dest == slot or (dest in self.acc and self.acc[dest]["id"] and self.acc[dest]["id"] != prov.fresh_id):
            dest = max(self.acc, default=-1) + 1
            self._active_slot_by_idx[target_raw_idx] = dest
        dest_entry = self.acc.setdefault(
            dest, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}, "extra_content": None},
        )
        self._rebind_id(dest, prov.fresh_id)
        self._argument_parts.setdefault(dest, []).extend(moved)
        if prov.moved_sig is not None:
            dest_entry["thought_signature"] = prov.moved_sig
        if prov.moved_extra is not None:
            dest_entry["extra_content"] = prov.moved_extra
        self._arg_scan.pop(dest, None)

    def _maybe_unwind_provisional(
        self, raw_idx: Any, tc_id: Optional[str], delta_name: Optional[str], delta_args: Optional[str],
    ) -> None:
        if not self._provisional:
            return
        if tc_id:
            for p_slot, prov in list(self._provisional.items()):
                if tc_id == prov.fresh_id:
                    other_idx = raw_idx is not None and self._active_slot_by_idx.get(raw_idx) != p_slot
                    diff_name = bool(delta_name and delta_name != self.acc[p_slot]["function"]["name"])
                    if other_idx or diff_name or (prov.orig_continued and raw_idx is None):
                        self._unwind_provisional(p_slot, target_raw_idx=raw_idx if raw_idx is not None else 0)
                        return
                if raw_idx is None and tc_id == prov.prev_id and (delta_args or delta_name):
                    self._unwind_provisional(p_slot)
                    return
        if raw_idx is not None:
            p_slot = self._active_slot_by_idx.get(raw_idx)
            if (
                p_slot is not None
                and p_slot in self._provisional
                and delta_args
                and not self._can_continue_arguments(p_slot, delta_args)
            ):
                self._unwind_provisional(p_slot)

    def _track_provisional(
        self,
        idx: int,
        is_provisional: bool,
        tc_id: Optional[str],
        prev_id: str,
        part_start: int,
        part_end: int,
        prev_sig: Any,
        prev_extra: Any,
        moved_sig: Any,
        moved_extra: Any,
        delta_args: Optional[str],
    ) -> None:
        if is_provisional and tc_id is not None:
            if not self._arguments_closed(idx):
                self._provisional[idx] = _Provisional(
                    fresh_id=tc_id,
                    prev_id=prev_id,
                    moved_indices=list(range(part_start, part_end)),
                    prev_sig=prev_sig,
                    prev_extra=prev_extra,
                    moved_sig=moved_sig,
                    moved_extra=moved_extra,
                )
        elif idx in self._provisional:
            prov = self._provisional[idx]
            if tc_id == prov.fresh_id:
                prov.moved_indices.extend(range(part_start, part_end))
                if moved_sig is not None:
                    prov.moved_sig = moved_sig
                if moved_extra is not None:
                    prov.moved_extra = moved_extra
            else:
                if moved_sig is not None:
                    prov.prev_sig = moved_sig
                if moved_extra is not None:
                    prov.prev_extra = moved_extra
                if tc_id and tc_id == prov.prev_id and (delta_args or "").strip(_JSON_WS):
                    prov.orig_continued = True
            if self._arguments_closed(idx):
                self._provisional.pop(idx, None)

    def feed(self, tc_delta) -> Optional[str]:
        """Merge one delta; return the tool name the first time it is complete."""
        tc_id = getattr(tc_delta, "id", None)
        if isinstance(tc_id, int):  # Poolside sends integer ids
            tc_id = str(tc_id)
        raw_idx = getattr(tc_delta, "index", None)
        tc_function = getattr(tc_delta, "function", None)
        delta_name = getattr(tc_function, "name", None)
        delta_args = getattr(tc_function, "arguments", None)

        self._maybe_unwind_provisional(raw_idx, tc_id, delta_name, delta_args)

        fresh_unseen = raw_idx is None and bool(tc_id) and tc_id not in self._slots_by_id
        idx = self._slot_for_delta(tc_delta, tc_id)

        entry = self.acc.setdefault(
            idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}, "extra_content": None},
        )
        parts = self._argument_parts.setdefault(idx, [])
        is_provisional = (
            fresh_unseen
            and idx != self._active_slot_by_idx.get(0)
            and idx in self._active_slot_by_idx.values()
            and not delta_name
            and bool(delta_args)
            and (delta_args or "").lstrip(_JSON_WS).startswith("{")
        )
        prev_id = entry["id"]
        prev_sig = entry.get("thought_signature")
        prev_extra = entry.get("extra_content")
        part_start = len(parts)
        if tc_id:
            self._rebind_id(idx, tc_id)
        moved_sig = None
        if tc_function:
            if delta_name:
                # Assignment, not +=: names arrive complete and some providers (MiniMax via
                # NVIDIA NIM) resend the full name every chunk — += gives "read_fileread_file".
                entry["function"]["name"] = delta_name
            if delta_args:
                parts.append(delta_args)
            # Some gateways sign Gemini 3 calls inside ``function``.
            if isinstance(fn_sig := field(tc_function, "thought_signature"), str) and fn_sig:
                entry["thought_signature"] = fn_sig
                moved_sig = fn_sig
        extra = getattr(tc_delta, "extra_content", None)
        if extra is None and hasattr(tc_delta, "model_extra"):
            extra = (tc_delta.model_extra if isinstance(tc_delta.model_extra, dict) else {}).get("extra_content")
        moved_extra = None
        if extra is not None:
            from agent.chat_completion_helpers import _dump_if_model
            moved_extra = _dump_if_model(extra)
            entry["extra_content"] = moved_extra
        self._track_provisional(
            idx, is_provisional, tc_id, prev_id, part_start, len(parts),
            prev_sig, prev_extra, moved_sig, moved_extra, delta_args,
        )
        name = entry["function"]["name"]
        if name and idx not in self._notified:
            self._notified.add(idx)
            return name
        return None
