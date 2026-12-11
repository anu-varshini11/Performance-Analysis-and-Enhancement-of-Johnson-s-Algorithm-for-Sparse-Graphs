import java.util.*;
import java.util.concurrent.*;

public class JohnsonNegativeWeightsScalingExperiment {
    static final long INF = Long.MAX_VALUE / 4;

    static class Edge {
        final int to;
        final long weight;
        Edge(int to, long weight) {
            this.to = to;
            this.weight = weight;
        }
    }

    static class Graph {
        final int n;
        final List<Edge>[] adj;

        @SuppressWarnings("unchecked")
        Graph(int n) {
            this.n = n;
            adj = new List[n];
            for (int i = 0; i < n; i++) adj[i] = new ArrayList<>();
        }

        void addEdge(int u, int v, long w) {
            adj[u].add(new Edge(v, w));
        }

        int edgeCount() {
            int count = 0;
            for (List<Edge> edges : adj) count += edges.size();
            return count;
        }

        int negativeEdgeCount() {
            int count = 0;
            for (List<Edge> edges : adj) {
                for (Edge e : edges) if (e.weight < 0) count++;
            }
            return count;
        }

        long minEdgeWeight() {
            long min = Long.MAX_VALUE;
            for (List<Edge> edges : adj) {
                for (Edge e : edges) min = Math.min(min, e.weight);
            }
            return min;
        }
    }

    static long edgeKey(int u, int v) {
        return ((long) u << 32) | (v & 0xffffffffL);
    }

    static Graph generateNegativeEdgeGraph(int n, long seed) {
        Random random = new Random(seed);
        int[] potential = new int[n];
        for (int i = 0; i < n; i++) potential[i] = random.nextInt(101);

        Graph graph = new Graph(n);
        Set<Long> seen = new HashSet<>();

        // The underlying base weights are positive. Transforming each edge
        // by potential[v] - potential[u] preserves every cycle's total base cost,
        // so this construction has no negative-weight cycle.
        for (int u = 0; u < n; u++) {
            int v = (u + 1) % n;
            long baseWeight = 1 + random.nextInt(20);
            graph.addEdge(u, v, baseWeight + potential[v] - potential[u]);
            seen.add(edgeKey(u, v));
        }

        int targetExtraEdges = 3 * n;
        int added = 0;
        while (added < targetExtraEdges) {
            int u = random.nextInt(n);
            int v = random.nextInt(n);
            if (u == v) continue;
            if (!seen.add(edgeKey(u, v))) continue;

            long baseWeight = 1 + random.nextInt(20);
            graph.addEdge(u, v, baseWeight + potential[v] - potential[u]);
            added++;
        }
        return graph;
    }

    static long[] bellmanFordPotentials(Graph graph) {
        int n = graph.n;
        // Equivalent to adding a zero-weight super-source to every vertex.
        long[] h = new long[n];

        for (int iteration = 0; iteration < n; iteration++) {
            boolean changed = false;
            for (int u = 0; u < n; u++) {
                for (Edge e : graph.adj[u]) {
                    long candidate = h[u] + e.weight;
                    if (candidate < h[e.to]) {
                        h[e.to] = candidate;
                        changed = true;
                        if (iteration == n - 1) {
                            throw new IllegalArgumentException(
                                    "Negative-weight cycle detected.");
                        }
                    }
                }
            }
            if (!changed) break;
        }
        return h;
    }

    static Graph reweight(Graph graph, long[] h) {
        Graph result = new Graph(graph.n);
        for (int u = 0; u < graph.n; u++) {
            for (Edge e : graph.adj[u]) {
                long wPrime = e.weight + h[u] - h[e.to];
                if (wPrime < 0) {
                    throw new IllegalStateException(
                            "Reweighting produced a negative edge: " + wPrime);
                }
                result.addEdge(u, e.to, wPrime);
            }
        }
        return result;
    }

    static long[] dijkstra(Graph graph, int source) {
        long[] dist = new long[graph.n];
        Arrays.fill(dist, INF);
        dist[source] = 0;

        PriorityQueue<long[]> pq =
                new PriorityQueue<>(Comparator.comparingLong(a -> a[1]));
        pq.offer(new long[]{source, 0});

        while (!pq.isEmpty()) {
            long[] current = pq.poll();
            int u = (int) current[0];
            long d = current[1];
            if (d != dist[u]) continue;

            for (Edge e : graph.adj[u]) {
                long candidate = d + e.weight;
                if (candidate < dist[e.to]) {
                    dist[e.to] = candidate;
                    pq.offer(new long[]{e.to, candidate});
                }
            }
        }
        return dist;
    }

    static long[] restore(long[] dPrime, long[] h, int source) {
        long[] dist = dPrime.clone();
        for (int v = 0; v < dist.length; v++) {
            if (dist[v] != INF) dist[v] = dist[v] - h[source] + h[v];
        }
        return dist;
    }

    static long[][] sequentialJohnson(Graph graph) {
        long[] h = bellmanFordPotentials(graph);
        Graph reweighted = reweight(graph, h);
        long[][] all = new long[graph.n][];
        for (int s = 0; s < graph.n; s++) {
            all[s] = restore(dijkstra(reweighted, s), h, s);
        }
        return all;
    }

    static long[][] parallelJohnson(Graph graph, int workers)
            throws InterruptedException, ExecutionException {
        long[] h = bellmanFordPotentials(graph);
        Graph reweighted = reweight(graph, h);
        ExecutorService pool = Executors.newFixedThreadPool(workers);
        try {
            List<Future<long[]>> futures = new ArrayList<>();
            for (int s = 0; s < graph.n; s++) {
                final int source = s;
                futures.add(pool.submit(
                        () -> restore(dijkstra(reweighted, source), h, source)));
            }

            long[][] all = new long[graph.n][];
            for (int s = 0; s < graph.n; s++) all[s] = futures.get(s).get();
            return all;
        } finally {
            pool.shutdown();
            if (!pool.awaitTermination(1, TimeUnit.MINUTES)) pool.shutdownNow();
        }
    }

    static long[][] floydWarshall(Graph graph) {
        int n = graph.n;
        long[][] dist = new long[n][n];
        for (int i = 0; i < n; i++) {
            Arrays.fill(dist[i], INF);
            dist[i][i] = 0;
        }

        for (int u = 0; u < n; u++) {
            for (Edge e : graph.adj[u]) {
                if (e.weight < dist[u][e.to]) dist[u][e.to] = e.weight;
            }
        }

        for (int k = 0; k < n; k++) {
            for (int i = 0; i < n; i++) {
                if (dist[i][k] == INF) continue;
                for (int j = 0; j < n; j++) {
                    if (dist[k][j] == INF) continue;
                    long candidate = dist[i][k] + dist[k][j];
                    if (candidate < dist[i][j]) dist[i][j] = candidate;
                }
            }
        }
        return dist;
    }

    static boolean sameDistances(long[][] a, long[][] b) {
        if (a.length != b.length) return false;
        for (int i = 0; i < a.length; i++) {
            if (!Arrays.equals(a[i], b[i])) return false;
        }
        return true;
    }

    static long median(List<Long> values) {
        List<Long> copy = new ArrayList<>(values);
        Collections.sort(copy);
        return copy.get(copy.size() / 2);
    }

    static double ms(long nanos) {
        return nanos / 1_000_000.0;
    }

    public static void main(String[] args) throws Exception {
        int[] sizes = {100, 250, 500, 1000};
        int[] workerCounts = {1, 2, 4, 8};
        int repetitions = 5;
        int maxWorkers = Math.min(8, Runtime.getRuntime().availableProcessors());

        System.out.println("Available processors: " + Runtime.getRuntime().availableProcessors());
        System.out.println("Worker counts tested: " + Arrays.toString(workerCounts));
        System.out.println("Repetitions: " + repetitions);
        System.out.println("Graph construction: potential-transformed positive base weights");
        System.out.println();
        System.out.println("n,edges,negative_edges,min_edge,workers,seq_johnson_ms,"
                + "parallel_johnson_ms,floyd_warshall_ms,speedup,efficiency,"
                + "seq_vs_parallel,seq_vs_floyd");

        for (int n : sizes) {
            Graph graph = generateNegativeEdgeGraph(n, 20261026L + n);
            if (graph.negativeEdgeCount() == 0) {
                throw new IllegalStateException("Generated graph has no negative edges.");
            }

            // Warm up JVM code paths before timed repetitions.
            sequentialJohnson(graph);
            parallelJohnson(graph, Math.min(2, maxWorkers));
            if (n <= 500) floydWarshall(graph);

            List<Long> seqTimes = new ArrayList<>();
            List<Long> floydTimes = new ArrayList<>();
            boolean floydCorrect = true;
            long[][] reference = null;

            for (int r = 0; r < repetitions; r++) {
                long start = System.nanoTime();
                long[][] seq = sequentialJohnson(graph);
                seqTimes.add(System.nanoTime() - start);

                if (reference == null) reference = seq;
                else if (!sameDistances(reference, seq)) {
                    throw new IllegalStateException("Sequential Johnson result changed between runs.");
                }

                if (n <= 500) {
                    start = System.nanoTime();
                    long[][] floyd = floydWarshall(graph);
                    floydTimes.add(System.nanoTime() - start);
                    floydCorrect &= sameDistances(reference, floyd);
                }
            }

            long seqMedian = median(seqTimes);

            for (int workers : workerCounts) {
                if (workers > Runtime.getRuntime().availableProcessors()) continue;

                List<Long> parTimes = new ArrayList<>();
                boolean parallelCorrect = true;

                // Warm up each worker configuration.
                long[][] warm = parallelJohnson(graph, workers);
                parallelCorrect &= sameDistances(reference, warm);

                for (int r = 0; r < repetitions; r++) {
                    long start = System.nanoTime();
                    long[][] par = parallelJohnson(graph, workers);
                    parTimes.add(System.nanoTime() - start);
                    parallelCorrect &= sameDistances(reference, par);
                }

                long parMedian = median(parTimes);
                double speedup = (double) seqMedian / parMedian;
                double efficiency = speedup / workers;

                System.out.printf(Locale.US,
                        "%d,%d,%d,%d,%d,%.3f,%.3f,",
                        n, graph.edgeCount(), graph.negativeEdgeCount(),
                        graph.minEdgeWeight(), workers,
                        ms(seqMedian), ms(parMedian));

                if (n <= 500) {
                    System.out.printf(Locale.US, "%.3f,", ms(median(floydTimes)));
                } else {
                    System.out.print("NA,");
                }

                System.out.printf(Locale.US, "%.4f,%.4f,%s,%s%n",
                        speedup, efficiency,
                        parallelCorrect ? "PASS" : "FAIL",
                        n <= 500 ? (floydCorrect ? "PASS" : "FAIL") : "NA");
            }
        }

        System.out.println();
        System.out.println("Repeated Dijkstra is excluded because the original graphs contain negative edges.");
        System.out.println("Graphs are constructed to have negative edges but no negative-weight cycles.");
        System.out.println("Floyd-Warshall is run only for n <= 500 due to its cubic time complexity.");
        System.out.println("Graphs are synthetic models, not real satellite-network traces.");
    }
}
