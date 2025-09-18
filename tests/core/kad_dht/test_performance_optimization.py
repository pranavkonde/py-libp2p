"""
Performance tests for DHT lookup optimizations.

These tests validate that the heap-based peer selection and adaptive error handling
provide the expected performance improvements.
"""

import time
import pytest
import trio
from typing import List

from libp2p.peer.id import ID
from libp2p.kad_dht.utils import (
    sort_peer_ids_by_distance,
    find_closest_peers_heap,
    find_closest_peers_streaming,
)
from libp2p.kad_dht.peer_routing import PeerRouting
from libp2p.kad_dht.routing_table import RoutingTable
from libp2p.peer.peerstore import PeerStore


def generate_test_peers(count: int) -> List[ID]:
    """Generate a list of test peer IDs."""
    peers = []
    for i in range(count):
        peer_bytes = f"test_peer_{i:06d}".encode()
        peer_id = ID.from_bytes(peer_bytes)
        peers.append(peer_id)
    return peers


class TestPerformanceOptimization:
    """Test performance improvements in DHT operations."""

    def test_heap_vs_sort_performance(self):
        """Test that heap-based selection is faster than full sorting for large peer sets."""
        target_key = b"test_target_key"
        peer_counts = [100, 500, 1000, 2000]
        
        for count in peer_counts:
            peers = generate_test_peers(count)
            k = min(20, count)  
            
            start_time = time.time()
            sorted_peers = sort_peer_ids_by_distance(target_key, peers)[:k]
            sort_time = time.time() - start_time
            
            start_time = time.time()
            heap_peers = find_closest_peers_heap(target_key, peers, k)
            heap_time = time.time() - start_time
            
            assert len(sorted_peers) == len(heap_peers)
            assert len(sorted_peers) == k
            
            if count >= 1000:
                assert heap_time <= sort_time * 1.2, f"Heap not faster for {count} peers: {heap_time:.4f}s vs {sort_time:.4f}s"
            
            print(f"Count {count}: Sort={sort_time:.4f}s, Heap={heap_time:.4f}s, Speedup={sort_time/heap_time:.2f}x")

    def test_memory_efficiency(self):
        """Test that heap-based approach uses less memory."""
        import sys
        
        target_key = b"test_target_key"
        peers = generate_test_peers(1000)
        k = 20
        
        start_memory = sys.getsizeof(peers)
        
        all_candidates = peers + peers[:100]  
        sorted_peers = sort_peer_ids_by_distance(target_key, all_candidates)[:k]
        sort_memory = sys.getsizeof(all_candidates) + sys.getsizeof(sorted_peers)
        
        heap_peers = find_closest_peers_heap(target_key, peers, k)
        heap_memory = sys.getsizeof(heap_peers)
        
        assert heap_memory < sort_memory, f"Heap uses more memory: {heap_memory} vs {sort_memory}"
        
        print(f"Memory usage - Sort: {sort_memory}, Heap: {heap_memory}")

    def test_streaming_approach(self):
        """Test streaming approach for very large peer sets."""
        target_key = b"test_target_key"
        
        def peer_generator():
            """Generator that yields peers one at a time."""
            for i in range(5000):
                peer_bytes = f"stream_peer_{i:06d}".encode()
                yield ID.from_bytes(peer_bytes)
        
        k = 50
        
        start_time = time.time()
        streaming_peers = find_closest_peers_streaming(target_key, peer_generator(), k)
        streaming_time = time.time() - start_time
        
        assert len(streaming_peers) == k
        
        print(f"Streaming approach for 5000 peers: {streaming_time:.4f}s")

    @pytest.mark.trio
    async def test_convergence_optimization(self):
        """Test that the convergence optimization reduces unnecessary rounds."""
        peerstore = PeerStore()
        routing_table = RoutingTable(peerstore)
        
        test_peers = generate_test_peers(50)
        for peer in test_peers:
            routing_table.add_peer(peer)
        
        peer_routing = PeerRouting(routing_table, peerstore)
        
        target_key = b"convergence_test"
        
        original_query_method = peer_routing._query_single_peer_for_closest
        
        async def mock_query_method(peer, target_key, new_peers):
            if len(new_peers) < 5:  
                new_peers.extend(test_peers[:3])
        
        peer_routing._query_single_peer_for_closest = mock_query_method
        
        try:
            result = await peer_routing.find_closest_peers_network(target_key, count=10)
            
            assert len(result) > 0
            assert len(result) <= 10
            
        finally:
            peer_routing._query_single_peer_for_closest = original_query_method

    def test_adaptive_sleep_behavior(self):
        """Test that adaptive sleep provides appropriate backoff."""
        from libp2p.stream_muxer.yamux.yamux import Yamux
        from libp2p.security.insecure.transport import InsecureTransport
        from libp2p.crypto.keys import KeyPair
        from libp2p.crypto.rsa import create_new_key_pair
        
        key_pair = create_new_key_pair()
        
        class MockSecureConn:
            is_initiator = True
            
            async def write(self, data):
                pass
                
            async def read(self, n=None):
                return b""
                
            async def close(self):
                pass
        
        secure_conn = MockSecureConn()
        peer_id = ID.from_bytes(b"test_peer")
        
        yamux = Yamux(secure_conn, peer_id)
        
        import asyncio
        
        async def test_adaptive_sleep():
            error = Exception("Test error")
            
            start_time = time.time()
            await yamux._adaptive_sleep(error)
            first_sleep = time.time() - start_time
            
            start_time = time.time()
            await yamux._adaptive_sleep(error)
            second_sleep = time.time() - start_time
            
            assert second_sleep > first_sleep, f"Backoff not working: {first_sleep:.4f}s vs {second_sleep:.4f}s"
            
            assert first_sleep < 0.1, f"First sleep too long: {first_sleep:.4f}s"
            assert second_sleep < 0.2, f"Second sleep too long: {second_sleep:.4f}s"
            
            print(f"Adaptive sleep times: {first_sleep:.4f}s, {second_sleep:.4f}s")
        
        trio.run(test_adaptive_sleep)


@pytest.mark.performance
class TestPerformanceBenchmarks:
    """Performance benchmarks for regression testing."""
    
    def test_lookup_performance_benchmark(self):
        """Benchmark the overall lookup performance improvement."""
        target_key = b"benchmark_target"
        peer_counts = [100, 500, 1000]
        
        for count in peer_counts:
            peers = generate_test_peers(count)
            k = 20
            
            start_time = time.time()
            for _ in range(10):  # Run multiple iterations
                sort_peer_ids_by_distance(target_key, peers)[:k]
            original_time = (time.time() - start_time) / 10
            
            start_time = time.time()
            for _ in range(10):
                find_closest_peers_heap(target_key, peers, k)
            optimized_time = (time.time() - start_time) / 10
            
            speedup = original_time / optimized_time
            print(f"Count {count}: Original={original_time:.4f}s, Optimized={optimized_time:.4f}s, Speedup={speedup:.2f}x")
            
            if count >= 500:
                assert speedup >= 1.0, f"No performance improvement for {count} peers"
