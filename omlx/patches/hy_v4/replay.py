# SPDX-License-Identifier: Apache-2.0
"""Recover the original Hy4 assistant tokens from cached Engram histories."""

from __future__ import annotations

import logging
from array import array
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable
from itertools import accumulate, chain

from safetensors import SafetensorError, safe_open
from tokenizers import Tokenizer, decoders, models

from ...cache.paged_cache import compute_block_hash
from ...cache.paged_ssd_cache import PagedSSDBlockMetadata, PagedSSDCacheManager

logger = logging.getLogger(__name__)

_HISTORY = "layer_0_sub_2_state_0"
_HEADER = (
    "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"
)
_END = "<｜hy_end:opensource｜>"


class Hy4ReplayIndex:
    """Match byte-identical chat history along the live SSD block tree."""

    def __init__(self, backend: Tokenizer):
        self.backend = backend
        self.header = backend.encode(_HEADER, add_special_tokens=False).ids
        self.end = backend.token_to_id(_END)
        # ByteLevel 用可列印字元表示位元組. 工具標記未必在 all_special_ids 內.
        added = backend.get_added_tokens_decoder()
        self.pieces = {
            token: f"\0{token}\0" if token in added or "\0" in piece else piece
            for piece, token in backend.get_vocab().items()
        }
        self.blocks: dict[bytes, tuple[array, str]] = {}
        self.revision: str | None = None

    @classmethod
    def for_tokenizer(cls, tokenizer) -> Hy4ReplayIndex | None:
        """Only ByteLevel BPE gives a lossless piece representation here."""
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if (
            not isinstance(backend, Tokenizer)
            or not isinstance(backend.model, models.BPE)
            or not isinstance(backend.decoder, decoders.ByteLevel)
            or backend.token_to_id(_END) is None
            or backend.token_to_id("<｜hy_start:opensource｜>") is None
            or backend.token_to_id("<｜hy_middle:opensource｜>") is None
            or backend.token_to_id("<think:opensource>") is None
        ):
            return None
        return cls(backend)

    def _outside_replies(self, ids: list[int]):
        start = cursor = 0
        while cursor < len(ids):
            try:
                pos = ids.index(self.header[0], cursor)
            except ValueError:
                break
            cursor = pos + 1
            body = pos + len(self.header)
            if ids[pos:body] != self.header:
                continue
            try:
                end = ids.index(self.end, body)
            except ValueError:
                break
            if self.header[0] in ids[body:end]:
                break
            yield ids[start:body]
            start = end
            cursor = end + 1
        yield ids[start:]

    def _block(
        self,
        manager: PagedSSDCacheManager,
        meta: PagedSSDBlockMetadata,
        revision: str | None,
    ) -> tuple[array, str] | None:
        key = meta.block_hash
        if key in self.blocks:
            return self.blocks[key]
        shape = [1, 1, meta.token_count, 1]
        buffered = manager.buffered_tensor(key, _HISTORY)
        if buffered is not None:
            raw, dtype, dims = buffered
            if dtype != "I32" or dims != shape:
                return None
        else:
            try:
                with safe_open(meta.file_path, framework="np") as f:
                    view = f.get_slice(_HISTORY)
                    if view.get_shape() != shape or view.get_dtype() != "I32":
                        return None
                    raw = view[:].tobytes()
            except (OSError, SafetensorError) as exc:
                logger.debug("Cannot read Hy4 Engram history: %s", exc)
                return None
        ids = array("i", raw)
        # 含圖片或轉接器額外鍵的區塊無法通過這項比對.
        if (
            compute_block_hash(
                meta.parent_hash,
                ids.tolist(),
                model_name=meta.model_name,
                cache_revision=revision,
            )
            != key
        ):
            return None
        try:
            text = "".join(map(self.pieces.__getitem__, ids))
        except KeyError:
            return None
        self.blocks[key] = ids, text
        return ids, text

    def restore(
        self,
        prompt: list[int],
        limit: int,
        manager: PagedSSDCacheManager,
        model_name: str,
        revision: str | None,
        block_size: int,
        pending: Iterable[list[int]],
    ) -> list[int]:
        """Choose the longest usable prefix before freshness and SSD prefetch."""
        if len(prompt) > limit:
            return prompt
        leading = next(self._outside_replies(prompt))
        if len(leading) == len(prompt):
            return prompt
        if self.revision != revision:
            self.blocks.clear()
            self.revision = revision
        blocks = manager.replay_blocks()
        for key in self.blocks.keys() - blocks.keys():
            del self.blocks[key]
        base = len(leading) // block_size * block_size
        root = None
        complete = True
        for offset in range(0, base, block_size):
            root = compute_block_hash(
                root,
                prompt[offset : offset + block_size],
                model_name=model_name,
                cache_revision=revision,
            )
            if root not in blocks:
                complete = False
                break
        parts = list(map(self.pieces.get, prompt))
        if not all(parts):
            return prompt
        text = "".join(parts)
        boundaries = list(accumulate(map(len, parts), initial=0))
        children = defaultdict(list)
        for meta in blocks.values():
            if meta.model_name == model_name and meta.block_size == block_size:
                children[meta.parent_hash].append(meta)

        best = 0
        latest = 0.0
        best_path = ()
        exact = 0

        def consider(offset, count, path, unchanged, created):
            nonlocal best, latest, best_path, exact
            cut = bisect_left(boundaries, offset)
            if boundaries[cut] != offset:
                return
            if unchanged:
                exact = max(exact, cut)
            if (cut, created) > (best, latest) and count + len(prompt) - cut <= limit:
                best, latest, best_path = cut, created, path

        # 區塊結尾可能落在新 token 中間. 繼續找下一塊, 只在共用邊界接回原提示.
        stack = []
        if complete:
            stack.append((root, boundaries[base], base, (prompt[:base],), True))
        while stack:
            parent, offset, count, path, same = stack.pop()
            for meta in children.get(parent, ()):
                block = self._block(manager, meta, revision)
                if block is None:
                    continue
                ids, fragment = block
                if not text.startswith(fragment, offset):
                    continue
                end = offset + len(fragment)
                size = count + len(ids)
                unchanged = same and ids.tolist() == prompt[count:size]
                branch = path + (ids,)
                if len(ids) == block_size:
                    stack.append((meta.block_hash, end, size, branch, unchanged))
                elif not meta.tail_terminal:
                    continue
                consider(end, size, branch, unchanged, meta.created_at)

        for seq in pending:
            try:
                fragment = "".join(map(self.pieces.__getitem__, seq))
            except KeyError:
                continue
            if text.startswith(fragment):
                consider(
                    len(fragment),
                    len(seq),
                    (seq,),
                    prompt[: len(seq)] == seq,
                    float("inf"),
                )
        if best <= exact:
            return prompt
        restored = list(chain.from_iterable(best_path)) + prompt[best:]
        if list(self._outside_replies(prompt)) != list(self._outside_replies(restored)):
            return prompt
        rendered = self.backend.decode(prompt, skip_special_tokens=False)
        if (
            "\ufffd" in rendered
            or self.backend.decode(restored, skip_special_tokens=False) != rendered
        ):
            return prompt
        logger.info(
            "Hy4 history replay: rendered=%d stored=%d prompt=%d",
            best,
            len(restored) - len(prompt) + best,
            len(restored),
        )
        return restored
