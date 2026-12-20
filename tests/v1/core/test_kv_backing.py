# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU reproducer for full-attention backing admission. Only backing is fake."""

import pytest
import torch

from vllm.distributed.kv_events import BlockRemoved, BlockStored
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.request import Request

BLOCK = 4


def make_manager(config=None):
    init_none_hash(sha256)
    spec = AttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    group = KVCacheGroup(
        {"layer": spec},
        config or FullAttentionManager.config(),
        BLOCK,
        spec.dcp_sharded,
    )
    return KVCacheManager(
        KVCacheConfig(num_blocks=11, kv_cache_tensors=[], kv_cache_groups=[group]),
        max_model_len=128,
        scheduler_block_size=BLOCK,
        hash_block_size=BLOCK,
        enable_kv_cache_events=True,
    )


def request(name, length, start=0):
    return Request(
        request_id=name,
        prompt_token_ids=list(range(start, start + length)),
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


def page(block_id):
    # Two data blocks per fake page. ID 0 is native padding.
    return (block_id - 1) // 2


class Backing:
    def __init__(self, resident=()):
        self.owner = dict.fromkeys(resident, 0)
        self.pages = {page(i) for i in resident}
        self.attempts = []
        self.undone = []
        self.aborts = []
        self.quarantined = set()
        self.fail_page = None
        self.fail_commit = False

    def reserve(self, ids):
        self.attempts.append(ids)
        added = set()
        for i in ids:
            p = page(i)
            if p in self.pages:
                continue
            if p == self.fail_page:
                self.undo(added)
                return None
            self.pages.add(p)
            added.add(p)
        return Ticket(self, ids, added, len(self.attempts))

    def undo(self, added):
        self.pages.difference_update(added)
        self.undone.append(added)

    def last_reader(self, block_id, generation):
        # Separate completion input, not a side effect of logical free().
        if generation in self.quarantined:
            return
        if self.owner.get(block_id) == generation:
            del self.owner[block_id]
            if not any(page(i) == page(block_id) for i in self.owner):
                self.pages.remove(page(block_id))


class Ticket:
    def __init__(self, backing, ids, added, generation):
        self.backing, self.ids = backing, ids
        self.added, self.generation = added, generation

    def commit(self):
        if self.backing.fail_commit:
            raise RuntimeError("backing commit")
        self.backing.owner.update(dict.fromkeys(self.ids, self.generation))

    def abort(self, *, may_be_live):
        self.backing.aborts.append((self.generation, may_be_live))
        if may_be_live:
            self.backing.quarantined.add(self.generation)
        else:
            self.backing.undo(self.added)


def state(manager):
    pool = manager.block_pool
    (group,) = manager.coordinator.single_type_managers
    return {
        "queue": tuple(
            b.block_id for b in pool.free_block_queue.iter_blocks_after(None)
        ),
        "count": pool.get_num_free_blocks(),
        "blocks": tuple((b.ref_cnt, b.block_hash) for b in pool.blocks),
        "hashes": dict(pool.cached_block_hash_to_block._cache),
        "watchers": dict(pool._reuse_watchers),
        "tables": {k: [b.block_id for b in v] for k, v in group.req_to_blocks.items()},
        "cached": dict(group.num_cached_block),
        "pending": frozenset(getattr(pool, "_unmaterialized_block_ids", ())),
    }


def warm(on_reuse):
    manager = make_manager()
    prefix = request("prefix", 16)
    victim = request("victim", 8, 100)
    assert manager.allocate_slots(prefix, 16).get_block_ids() == ([1, 2, 3, 4],)
    assert manager.allocate_slots(victim, 8).get_block_ids() == ([5, 6],)
    manager.new_step_starts()
    manager.free(prefix)
    watched = manager.pop_blocks_for_free(victim)
    manager.block_pool.unpin_blocks(watched, on_reuse)
    manager.take_events()
    manager.take_new_block_ids()
    req = request("extend", 40)
    hits, n, boundary = manager.get_computed_blocks(req)
    assert n == 16 and hits.get_block_ids() == ([1, 2, 3, 4],)
    return manager, req, hits, n, boundary


def publish(manager, req, hits, n, external):
    return manager.allocate_slots(
        req,
        24 - external,
        n,
        hits,
        num_external_computed_tokens=external,
        delay_cache_blocks=bool(external),
    )


def test_post_allocation_check_is_too_late():
    # Negative control. This test also runs on the unmodified manager.
    seen = []
    manager, req, hits, n, _ = warm(lambda b: seen.append(b.block_id))
    backing = Backing(range(1, 7))
    backing.fail_page = 4
    (ids,) = publish(manager, req, hits, n, 0).get_block_ids()
    assert backing.reserve(tuple(ids)) is None
    assert backing.undone == [{3}] and backing.pages == {0, 1, 2}
    assert sorted(seen) == [5, 6]
    assert manager.get_block_ids(req.request_id) == ([1, 2, 3, 4, *ids],)
    assert any(isinstance(e, BlockRemoved) for e in manager.take_events())


def test_unsupported_manager_rejected_before_pruning():
    manager = make_manager(SlidingWindowManager.config(sliding_window=8))
    req = request("window", 28)
    assert manager.allocate_slots(req, 24) is not None
    req.num_computed_tokens = 24
    before = state(manager)
    backing = Backing()
    manager.reserve_backing = backing.reserve
    with pytest.raises(NotImplementedError, match="full attention"):
        manager.allocate_slots(req, 4, reserved_blocks=10)
    assert state(manager) == before and not backing.attempts


def test_zero_ref_prefix_keeps_backing_when_suffix_shares_page():
    manager = make_manager()
    backing = Backing()
    manager.reserve_backing = backing.reserve
    first = request("first", BLOCK)
    (hit,) = manager.allocate_slots(first, BLOCK).blocks[0]
    prefix = hit.block_id
    assert hit.ref_cnt == 1 and backing.owner == {prefix: 1}

    manager.new_step_starts()
    manager.free(first)
    assert hit.ref_cnt == 0 and backing.pages == {page(prefix)}
    assert backing.owner == {prefix: 1}

    second = request("second", 2 * BLOCK)
    hits, n, _ = manager.get_computed_blocks(second)
    assert n == BLOCK and hits.blocks[0][0] is hit and hit.ref_cnt == 0
    (suffix,) = manager.allocate_slots(second, BLOCK, n, hits).get_block_ids()[0]
    assert hit.ref_cnt == 1 and manager.get_block_ids("second") == ([prefix, suffix],)
    assert page(prefix) == page(suffix) and backing.pages == {page(prefix)}
    assert backing.attempts == [(prefix,), (suffix,)]
    assert backing.owner == {prefix: 1, suffix: 2}


def test_rejected_growth_keeps_running_table():
    manager = make_manager()
    req = request("running", 24)
    manager.allocate_slots(req, 8)
    req.num_computed_tokens = 8
    manager.new_step_starts()
    backing = Backing([1, 2])
    manager.reserve_backing = backing.reserve
    before = state(manager)
    assert before["tables"]["running"] == [1, 2]
    backing.fail_page = 2
    assert manager.allocate_slots(req, 16) is None
    assert state(manager) == before and backing.pages == {0}
    backing.fail_page = None
    assert manager.allocate_slots(req, 16).get_block_ids() == ([3, 4, 5, 6],)
    assert backing.attempts == [(3, 4, 5, 6)] * 2


@pytest.mark.parametrize(
    "failure,external", [("map", 0), ("map", 8), ("commit", 0), ("watcher", 0)]
)
def test_prefix_admission(failure, external):
    # Main sorts returned IDs after eviction. Compare to this revision's own
    # publication order, independently of which IDs the free queue selects.
    native, original, blocks, count, _ = warm(lambda b: None)
    result = publish(native, original, blocks, count, external)
    table = native.get_block_ids(original.request_id)
    assert table[0][:4] == [1, 2, 3, 4] and sorted(table[0][4:]) == list(range(5, 11))
    seen = []

    def reused(block):
        seen.append(block.block_id)
        if failure == "watcher":
            raise RuntimeError("reuse callback")

    manager, req, hits, n, boundary = warm(reused)
    before = state(manager)
    assert before["queue"][:8] == (7, 8, 9, 10, 4, 3, 2, 1)
    assert (
        before["count"] == 10
        and len(before["hashes"]) == 6
        and set(before["watchers"]) == {5, 6}
    )
    watched = before["queue"][-2:]
    expected = (7, 8, 9, 10, *watched)
    backing = Backing(range(1, 7))
    manager.reserve_backing = backing.reserve

    def allocate():
        return publish(manager, req, hits, n, external)

    if failure == "watcher":
        # Native pop and hit adoption are already observable. Stop, don't recycle.
        with pytest.raises(RuntimeError, match="reuse callback"):
            allocate()
        assert seen == [watched[0]] and state(manager) != before
        assert backing.aborts == [(1, True)] and not backing.undone
        for i in expected:
            backing.last_reader(i, 1)
        assert backing.pages == set(range(5))
        return

    if failure == "map":
        backing.fail_page = 4  # page 3 was already mapped
        assert allocate() is None
        assert not backing.aborts and backing.undone == [{3}]
        backing.fail_page = None
    else:
        backing.fail_commit = True
        with pytest.raises(RuntimeError, match="backing commit"):
            allocate()
        assert backing.aborts == [(1, False)] and backing.undone == [{3, 4}]
        backing.fail_commit = False

    assert backing.attempts == [expected]
    assert backing.pages == {0, 1, 2}
    assert backing.owner == dict.fromkeys(range(1, 7), 0)
    assert state(manager) == before and seen == []
    assert manager.take_events() == manager.take_new_block_ids() == []
    assert manager.take_kv_cache_block_copies() == ([], [])
    assert manager.get_computed_blocks(req) == (hits, n, boundary)

    assert allocate().get_block_ids() == result.get_block_ids()
    assert manager.get_block_ids(req.request_id) == table
    assert seen == list(watched)
    events = manager.take_events()
    assert any(isinstance(e, BlockRemoved) for e in events)
    assert any(isinstance(e, BlockStored) for e in events) == (not external)
    assert backing.attempts == [expected, expected]
    assert all(backing.owner[i] == 2 for i in expected)
    assert backing.pages == set(range(5))


def test_late_completion_after_reuse():
    manager = make_manager()
    backing = Backing()
    manager.reserve_backing = backing.reserve
    old = request("old", 8)
    first, second = manager.allocate_slots(
        old, 8, delay_cache_blocks=True
    ).get_block_ids()[0]
    sibling = manager.block_pool.blocks[first]
    manager.block_pool.touch([sibling])
    manager.free(old)
    assert backing.pages == {0}
    new = request("new", 4)
    assert manager.allocate_slots(new, 4).get_block_ids() == ([second],)
    backing.last_reader(second, 1)
    assert backing.owner == {first: 1, second: 2} and backing.pages == {0}
    manager.block_pool.free_blocks([sibling])
    backing.last_reader(first, 1)
    assert backing.owner == {second: 2} and backing.pages == {0}
    manager.free(new)
    manager.reset_prefix_cache()
    backing.last_reader(second, 2)
    assert backing.pages == set()
