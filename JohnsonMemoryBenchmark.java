import java.util.*;
import java.util.concurrent.*;

public class JohnsonMemoryBenchmark {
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
            for (int i = 0; i < n; i++) adj[i] = new ArrayList<>();
        }

        void addEdge(int u, int v, long w) {
            adj[u].add(new Edge(v, w));
        }

        int edgeCount() {
            int total = 0;
            for (List<Edge> list : adj) total += list.size();
            return total;
        }
    }

    static Graph generateGraph(int n, long seed) {
        Random random = new Random(seed);
        Graph g = new Graph(n);
        Set<Long> seen = new HashSet<>();

        // Directed ring ensures every vertex is reachable from every other vertex.
        for (int u = 0; u < n; u++) {
            int v = (u + 1) % n;
            g.addEdge(u, v, 1 + random.nextInt(20));
            seen.add(key(u, v));
        }

        // Add 3n more unique directed edges to form a sparse graph.
        
// Add up to 3n unique directed edges safely.
long maxAdditionalEdges = (long) n * (n - 2);
int target = (int) Math.min(3L * n, maxAdditionalEdges);
int added = 0;

while (added < target) {
    int u = random.nextInt(n);
    int v = random.nextInt(n);

    if (u == v) continue;

    if (seen.add(key(u, v))) {
        g.addEdge(u, v, 1 + random.nextInt(20));
        added++;
    }
}

        return g;
    }

    static long key(int u, int v) {
        return ((long) u << 32) | (v & 0xffffffffL);
    }

    static long[] dijkstra(Graph g, int source) {
        long[] dist = new long[g.n];
        Arrays.fill(dist, INF);
        dist[source] = 0;
        PriorityQueue<long[]> pq =
                new PriorityQueue<>(Comparator.comparingLong(a -> a[1]));
        pq.offer(new long[]{source, 0});

        while (!pq.isEmpty()) {
            long[] item = pq.poll();
            int u = (int) item[0];
            long d = item[1];
            if (d != dist[u]) continue;

            for (Edge e : g.adj[u]) {
                long candidate = d + e.weight;
                if (candidate < dist[e.to]) {
                    dist[e.to] = candidate;
                    pq.offer(new long[]{e.to, candidate});
                }
            }
        }
        return dist;
    }

    static long[][] repeatedDijkstra(Graph g) {
        long[][] result = new long[g.n][];
        for (int s = 0; s < g.n; s++) result[s] = dijkstra(g, s);
        return result;
    }

    static long[][] floydWarshall(Graph g) {
        int n = g.n;
        long[][] d = new long[n][n];
        for (int i = 0; i < n; i++) {
            Arrays.fill(d[i], INF);
            d[i][i] = 0;
        }
        for (int u = 0; u < n; u++) {
            for (Edge e : g.adj[u]) {
                if (e.weight < d[u][e.to]) d[u][e.to] = e.weight;
            }
        }
        for (int k = 0; k < n; k++) {
            for (int i = 0; i < n; i++) {
                if (d[i][k] == INF) continue;
                for (int j = 0; j < n; j++) {
                    if (d[k][j] == INF) continue;
                    long candidate = d[i][k] + d[k][j];
                    if (candidate < d[i][j]) d[i][j] = candidate;
                }
            }
        }
        return d;
    }

    static long[] bellmanFordPotentials(Graph g) {
        long[] h = new long[g.n];
        for (int iteration = 0; iteration < g.n; iteration++) {
            boolean changed = false;
            for (int u = 0; u < g.n; u++) {
                for (Edge e : g.adj[u]) {
                    long candidate = h[u] + e.weight;
                    if (candidate < h[e.to]) {
                        h[e.to] = candidate;
                        changed = true;
                        if (iteration == g.n - 1) {
                            throw new IllegalArgumentException("Negative-weight cycle detected.");
                        }
                    }
                }
            }
            if (!changed) break;
        }
        return h;
    }

    static Graph reweight(Graph g, long[] h) {
        Graph r = new Graph(g.n);
        for (int u = 0; u < g.n; u++) {
            for (Edge e : g.adj[u]) {
                long w = e.weight + h[u] - h[e.to];
                if (w < 0) throw new IllegalStateException("Negative reweighted edge.");
                r.addEdge(u, e.to, w);
            }
        }
        return r;
    }

    static long[] restore(long[] dPrime, long[] h, int source) {
        long[] d = dPrime.clone();
        for (int v = 0; v < d.length; v++) {
            if (d[v] != INF) d[v] = d[v] - h[source] + h[v];
        }
        return d;
    }

    static long[][] sequentialJohnson(Graph g) {
        long[] h = bellmanFordPotentials(g);
        Graph r = reweight(g, h);
        long[][] all = new long[g.n][];
        for (int s = 0; s < g.n; s++) all[s] = restore(dijkstra(r, s), h, s);
        return all;
    }

    static long[][] parallelJohnson(Graph g, int workers)
            throws InterruptedException, ExecutionException {
        long[] h = bellmanFordPotentials(g);
        Graph r = reweight(g, h);
        ExecutorService pool = Executors.newFixedThreadPool(workers);
        try {
            List<Future<long[]>> futures = new ArrayList<>();
            for (int s = 0; s < g.n; s++) {
                final int source = s;
                futures.add(pool.submit(() -> restore(dijkstra(r, source), h, source)));
            }
            long[][] all = new long[g.n][];
            for (int s = 0; s < g.n; s++) all[s] = futures.get(s).get();
            return all;
        } finally {
            pool.shutdown();
            if (!pool.awaitTermination(1, TimeUnit.MINUTES)) pool.shutdownNow();
        }
    }

    static long checksum(long[][] matrix) {
        long sum = 0;
        for (int i = 0; i < matrix.length; i++) {
            for (int j = 0; j < matrix[i].length; j++) {
                long value = matrix[i][j];
                if (value != INF) sum = (sum * 31 + value + i + j) & 0x7fffffffffffffffL;
            }
        }
        return sum;
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: java JohnsonMemoryBenchmark <seq|par|dijkstra|floyd> <vertices> [workers]");
            System.exit(2);
        }

        String algorithm = args[0].toLowerCase(Locale.ROOT);
        int n = Integer.parseInt(args[1]);
        int workers = args.length >= 3 ? Integer.parseInt(args[2]) : 8;
        if (n < 2) throw new IllegalArgumentException("vertices must be at least 2");
        if (workers < 1) throw new IllegalArgumentException("workers must be at least 1");
        if (algorithm.equals("floyd") && n > 1000) {
            throw new IllegalArgumentException("For this benchmark, use Floyd-Warshall only with n <= 1000.");
        }

        Graph graph = generateGraph(n, 20261026L + n);
        long start = System.nanoTime();
        long[][] result;

        switch (algorithm) {
            case "seq":
                result = sequentialJohnson(graph);
                break;
            case "par":
                result = parallelJohnson(graph, workers);
                break;
            case "dijkstra":
                result = repeatedDijkstra(graph);
                break;
            case "floyd":
                result = floydWarshall(graph);
                break;
            default:
                throw new IllegalArgumentException("Unknown algorithm: " + algorithm);
        }

        long elapsed = System.nanoTime() - start;
        // Consume the output so the complete result is traversed and retained for the measurement.
        long sum = checksum(result);
        System.out.printf(Locale.US,
                "algorithm=%s,n=%d,edges=%d,workers=%d,elapsed_ms=%.3f,checksum=%d%n",
                algorithm, n, graph.edgeCount(), algorithm.equals("par") ? workers : 1,
                elapsed / 1_000_000.0, sum);
    }
}
