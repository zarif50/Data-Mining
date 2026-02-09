package wekawithjava;

import weka.core.Instances;
import weka.clusterers.SimpleKMeans;
import weka.clusterers.EM;

import java.util.HashMap;
import java.util.Map;

public class ClusteringRunner {

    public static void runKMeansAndEMWithClassProfile(Instances dataWithClass, int minK, int maxK) throws Exception {
        System.out.println("\n================ Unsupervised Learning ================");

        // Prepare clustering data (remove class)
        Instances d = new Instances(dataWithClass);
        int cls = d.classIndex();
        d.setClassIndex(-1);

        // -------- KMeans multi-K + best SSE --------
        double bestSSE = Double.MAX_VALUE;
        int bestK = minK;
        
        // 🎨 NEW: Store for visualization
        int[] kValues = new int[maxK - minK + 1];
        double[] sseValues = new double[maxK - minK + 1];
        int idx = 0;

        for (int k = minK; k <= maxK; k++) {
            SimpleKMeans km = new SimpleKMeans();
            km.setNumClusters(k);
            km.setSeed(1);
            km.setPreserveInstancesOrder(true);
            km.buildClusterer(d);

            double sse = km.getSquaredError();
            System.out.printf("KMeans K=%d -> SSE=%.4f%n", k, sse);
            
            // 🎨 NEW: Store values for plotting
            kValues[idx] = k;
            sseValues[idx] = sse;
            idx++;

            if (sse < bestSSE) {
                bestSSE = sse;
                bestK = k;
            }
        }
        
        // 🎨 NEW: Show elbow curve
        ChartUtils.showKMeansElbowCurve(kValues, sseValues);

        System.out.println("Best K by SSE: " + bestK);

        // Build bestK and profile clusters by class
        SimpleKMeans km = new SimpleKMeans();
        km.setNumClusters(bestK);
        km.setSeed(1);
        km.setPreserveInstancesOrder(true);
        km.buildClusterer(d);

        int[] assign = km.getAssignments();
        Map<Integer, int[]> counts = new HashMap<>();

        for (int i = 0; i < assign.length; i++) {
            counts.putIfAbsent(assign[i], new int[dataWithClass.numClasses()]);
            int actual = (int) dataWithClass.instance(i).value(cls);
            counts.get(assign[i])[actual]++;
        }

        System.out.println("\nKMeans Cluster Class Profile:");
        for (int c = 0; c < bestK; c++) {
            int[] arr = counts.getOrDefault(c, new int[dataWithClass.numClasses()]);
            System.out.print("Cluster " + c + ": ");
            for (int j = 0; j < arr.length; j++) {
                System.out.print(dataWithClass.classAttribute().value(j) + "=" + arr[j] + " ");
            }
            System.out.println();
        }

        // -------- EM clustering --------
        EM em = new EM();
        em.setSeed(1);
        em.setMaxIterations(100);
        em.buildClusterer(d);

        System.out.println("\n--- EM Model ---");
        System.out.println(em);
    }
}