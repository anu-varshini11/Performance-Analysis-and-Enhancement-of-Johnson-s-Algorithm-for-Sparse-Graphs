import java.util.*;
import java.util.concurrent.*;

public class JohnsonSatelliteResearchScaling {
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
            this.adj = new List[n];
            for (int i = 0; i < n; i++) {
                adj[i] = new ArrayList<>();
            }
        }

        void addEdge(int from, int to, long weight) {
            adj[from].add(new Edge(to, weight));
        }

        int edgeCount() {
            int count = 0;
            for (List<Edge> edges : adj) count += edges.size();
            return count;
        }
    }

    static class RunResult {
        final long[][] distances;
        final long totalNanos;
        final long preprocessingNanos;
        final long shortestPathNanos;

        RunResult(long[][] distances, long totalNanos,
                  long preprocessingNanos, long shortestPathNanos) {
            this.distances = distances;
            this.totalNanos = totalNanos;
            this.preprocessingNanos = preprocessingNanos;
            this.shortestPathNanos = shortestPathNanos;
        }
    }

    static Graph generateSparseGraph(int n, long seed) {
        Random random = new Random(seed);
        Graph graph = new Graph(n);

        // A directed ring makes the graph reachable from every vertex.
        // Positive weights ensure repeated Dijkstra is a valid baseline.
        for (int u = 0; u < n; u++) {
            int v = (u + 1) % n;
            graph.addEdge(u, v, 1 + random.nextInt(20));
        }

        // Add approximately 3n additional directed edges.
        // Self-loops and duplicate edges are avoided.
        Set<Long> existing = new HashSet<>();
        for (int u = 0; u < n; u++) {
            for (Edge edge : graph.adj[u]) {
                existing.add(((long) u << 32) | (edge.to & 0xffffffffL));
            }
        }

        int targetExtraEdges = 3 * n;
        int added = 0;
        while (added < targetExtraEdges) {
            int u = random.nextInt(n);
            int v = random.nextInt(n);
            if (u == v) continue;
            long key = ((long) u << 32) | (v & 0xffffffffL);
            if (existing.add(key)) {
                graph.addEdge(u, v, 1 + random.nextInt(20));
                added++;
            }
        }
        return graph;
    }

    static Graph copyGraph(Graph graph) {
        Graph copy = new Graph(graph.n);
        for (int u = 0; u < graph.n; u++) {
            for (Edge e : graph.adj[u]) {
                copy.addEdge(u, e.to, e.weight);
            }
        }
        return copy;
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
            long currentDistance = current[1];

            if (currentDistance != dist[u]) continue;

            for (Edge edge : graph.adj[u]) {
                long candidate = currentDistance + edge.weight;
                if (candidate < dist[edge.to]) {
                    dist[edge.to] = candidate;
                    pq.offer(new long[]{edge.to, candidate});
                }
            }
        }
        return dist;
    }

    static long[][] repeatedDijkstra(Graph graph) {
        long[][] all = new long[graph.n][];
        for (int source = 0; source < graph.n; source++) {
            all[source] = dijkstra(graph, source);
        }
        return all;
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
                if (e.weight < dist[u][e.to]) {
                    dist[u][e.to] = e.weight;
                }
            }
        }

        for (int k = 0; k < n; k++) {
            for (int i = 0; i < n; i++) {
                if (dist[i][k] == INF) continue;
                for (int j = 0; j < n; j++) {
                    if (dist[k][j] == INF) continue;
                    long candidate = dist[i][k] + dist[k][j];
                    if (candidate < dist[i][j]) {
                        dist[i][j] = candidate;
                    }
                }
            }
        }
        return dist;
    }

    static long[] bellmanFordPotentials(Graph graph) {
        int n = graph.n;
        long[] h = new long[n];

        // Equivalent to adding a zero-weight super-source to every vertex:
        // initialize every potential to zero.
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
                                    "Graph contains a negative-weight cycle.");
                        }
                    }
                }
            }
            if (!changed) break;
        }
        return h;
    }

    static Graph reweight(Graph graph, long[] h) {
        Graph reweighted = new Graph(graph.n);
        for (int u = 0; u < graph.n; u++) {
            for (Edge e : graph.adj[u]) {
                long newWeight = e.weight + h[u] - h[e.to];
                if (newWeight < 0) {
                    throw new IllegalStateException(
                            "Reweighting produced a negative edge.");
                }
                reweighted.addEdge(u, e.to, newWeight);
            }
        }
        return reweighted;
    }

    static long[] restoreDistances(long[] reweightedDistances, long[] h, int source) {
        long[] restored = reweightedDistances.clone();
        for (int v = 0; v < restored.length; v++) {
            if (restored[v] != INF) {
                restored[v] = restored[v] - h[source] + h[v];
            }
        }
        return restored;
    }

    static RunResult sequentialJohnson(Graph graph) {
        long totalStart = System.nanoTime();

        long prepStart = System.nanoTime();
        long[] h = bellmanFordPotentials(graph);
        Graph reweighted = reweight(graph, h);
        long prepEnd = System.nanoTime();

        long dijkstraStart = System.nanoTime();
        long[][] all = new long[graph.n][];
        for (int source = 0; source < graph.n; source++) {
            all[source] = restoreDistances(dijkstra(reweighted, source), h, source);
        }
        long dijkstraEnd = System.nanoTime();
        long totalEnd = System.nanoTime();

        return new RunResult(all, totalEnd - totalStart,
                prepEnd - prepStart, dijkstraEnd - dijkstraStart);
    }

    static RunResult parallelJohnson(Graph graph, int workers)
            throws InterruptedException, ExecutionException {
        long totalStart = System.nanoTime();

        long prepStart = System.nanoTime();
        long[] h = bellmanFordPotentials(graph);
        Graph reweighted = reweight(graph, h);
        long prepEnd = System.nanoTime();

        long dijkstraStart = System.nanoTime();
        ExecutorService pool = Executors.newFixedThreadPool(workers);
        try {
            List<Future<long[]>> futures = new ArrayList<>();
            for (int source = 0; source < graph.n; source++) {
                final int s = source;
                futures.add(pool.submit(() ->
                        restoreDistances(dijkstra(reweighted, s), h, s)));
            }

            long[][] all = new long[graph.n][];
            for (int source = 0; source < graph.n; source++) {
                all[source] = futures.get(source).get();
            }

            long dijkstraEnd = System.nanoTime();
            long totalEnd = System.nanoTime();
            return new RunResult(all, totalEnd - totalStart,
                    prepEnd - prepStart, dijkstraEnd - dijkstraStart);
        } finally {
            pool.shutdown();
            if (!pool.awaitTermination(1, TimeUnit.MINUTES)) {
                pool.shutdownNow();
            }
        }
    }

    static boolean sameDistances(long[][] a, long[][] b) {
        if (a.length != b.length) return false;
        for (int i = 0; i < a.length; i++) {
            if (!Arrays.equals(a[i], b[i])) return false;
        }
        return true;
    }

    static long median(List<Long> values) {
        List<Long> sorted = new ArrayList<>(values);
        Collections.sort(sorted);
        return sorted.get(sorted.size() / 2);
    }

    static long timedRepeatedDijkstra(Graph graph) {
        long start = System.nanoTime();
        repeatedDijkstra(graph);
        return System.nanoTime() - start;
    }

    static long timedFloydWarshall(Graph graph) {
        long start = System.nanoTime();
        floydWarshall(graph);
        return System.nanoTime() - start;
    }

    static double ms(long nanos) {
        return nanos / 1_000_000.0;
    }

    public static void main(String[] args) throws Exception {
        int[] sizes = {100, 250, 500, 1000};
        int[] workerCounts = {1, 2, 4, 8};
        int repetitions = 5;

        System.out.println("Available processors: " + Runtime.getRuntime().availableProcessors());
        System.out.println("Repetitions per configuration: " + repetitions);
        System.out.println("Worker counts tested: " + Arrays.toString(workerCounts));
        System.out.println();
        System.out.println("n,edges,workers,seq_total_ms,seq_prep_ms,seq_dijkstra_ms,"
                + "parallel_total_ms,parallel_prep_ms,parallel_dijkstra_ms,"
                + "speedup,efficiency,repeated_dijkstra_ms,floyd_warshall_ms,correct");

        for (int n : sizes) {
            Graph graph = generateSparseGraph(n, 20261026L + n);

            // Warm up JVM and code paths before collecting measurements.
            sequentialJohnson(graph);
            parallelJohnson(graph, Math.min(2, Runtime.getRuntime().availableProcessors()));
            repeatedDijkstra(graph);
            if (n <= 500) floydWarshall(graph);

            List<Long> seqTotals = new ArrayList<>();
            List<Long> seqPreps = new ArrayList<>();
            List<Long> seqDijkstras = new ArrayList<>();
            List<Long> repeatedTimes = new ArrayList<>();
            List<Long> floydTimes = new ArrayList<>();
            long[][] referenceDistances = null;

            for (int r = 0; r < repetitions; r++) {
                RunResult seq = sequentialJohnson(graph);
                seqTotals.add(seq.totalNanos);
                seqPreps.add(seq.preprocessingNanos);
                seqDijkstras.add(seq.shortestPathNanos);
                if (referenceDistances == null) referenceDistances = seq.distances;
                else if (!sameDistances(referenceDistances, seq.distances)) {
                    throw new IllegalStateException("Sequential Johnson results changed between runs.");
                }

                long repeatedStart = System.nanoTime();
                long[][] repeated = repeatedDijkstra(graph);
                repeatedTimes.add(System.nanoTime() - repeatedStart);
                if (!sameDistances(referenceDistances, repeated)) {
                    throw new IllegalStateException("Repeated Dijkstra correctness check failed.");
                }

                if (n <= 500) {
                    long floydStart = System.nanoTime();
                    long[][] floyd = floydWarshall(graph);
                    floydTimes.add(System.nanoTime() - floydStart);
                    if (!sameDistances(referenceDistances, floyd)) {
                        throw new IllegalStateException("Floyd-Warshall correctness check failed.");
                    }
                }
            }

            long seqMedian = median(seqTotals);

            for (int workers : workerCounts) {
                List<Long> parTotals = new ArrayList<>();
                List<Long> parPreps = new ArrayList<>();
                List<Long> parDijkstras = new ArrayList<>();
                boolean correct = true;

                // Warm up this worker configuration before timed repetitions.
                RunResult warm = parallelJohnson(graph, workers);
                correct &= sameDistances(referenceDistances, warm.distances);

                for (int r = 0; r < repetitions; r++) {
                    RunResult par = parallelJohnson(graph, workers);
                    parTotals.add(par.totalNanos);
                    parPreps.add(par.preprocessingNanos);
                    parDijkstras.add(par.shortestPathNanos);
                    correct &= sameDistances(referenceDistances, par.distances);
                }

                long parMedian = median(parTotals);
                double speedup = (double) seqMedian / parMedian;
                double efficiency = speedup / workers;

                System.out.printf(Locale.US,
                        "%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.3f,",
                        n, graph.edgeCount(), workers,
                        ms(seqMedian), ms(median(seqPreps)), ms(median(seqDijkstras)),
                        ms(parMedian), ms(median(parPreps)), ms(median(parDijkstras)),
                        speedup, efficiency, ms(median(repeatedTimes)));

                if (n <= 500) System.out.printf(Locale.US, "%.3f,", ms(median(floydTimes)));
                else System.out.print("NA,");

                System.out.println(correct ? "PASS" : "FAIL");
            }
        }

        System.out.println();
        System.out.println("Graph weights are positive; repeated Dijkstra is therefore a valid baseline.");
        System.out.println("Floyd-Warshall is measured only for n <= 500 due to its cubic time complexity.");
        System.out.println("Graphs are synthetic LEO-like models, not real satellite traces.");
        System.out.println("Memory usage is not measured in this version.");
    }
}
