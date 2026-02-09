package wekawithjava;

import weka.core.Instances;

/**
 * Simple version without JFreeChart - just prints to console
 * Replace this with the full version once JFreeChart is added
 */
public class ChartUtils {

    /**
     * Show class distribution (console version)
     */
    public static void showClassDistribution(Instances data) {
        System.out.println("\n========== CLASS DISTRIBUTION ==========");
        
        int cls = data.classIndex();
        int[] counts = new int[data.numClasses()];
        
        for (int i = 0; i < data.numInstances(); i++) {
            counts[(int) data.instance(i).value(cls)]++;
        }
        
        int total = data.numInstances();
        for (int i = 0; i < counts.length; i++) {
            String label = data.classAttribute().value(i);
            double percentage = (counts[i] * 100.0) / total;
            System.out.printf("  %s: %d instances (%.2f%%)%n", label, counts[i], percentage);
            
            // Simple ASCII bar chart
            int barLength = (int) (percentage / 2); // Scale to fit console
            System.out.print("  ");
            for (int j = 0; j < barLength; j++) {
                System.out.print("█");
            }
            System.out.println();
        }
        System.out.println("========================================\n");
    }

    /**
     * Compare model performance (console version)
     */
    public static void showModelComparison(String[] modelNames, double[] aucValues) {
        System.out.println("\n========== MODEL COMPARISON (ROC AUC) ==========");
        
        // Find max for scaling
        double maxAuc = 0;
        for (double auc : aucValues) {
            if (auc > maxAuc) maxAuc = auc;
        }
        
        for (int i = 0; i < modelNames.length; i++) {
            System.out.printf("  %-30s: %.4f ", modelNames[i], aucValues[i]);
            
            // ASCII bar chart
            int barLength = (int) (aucValues[i] * 50); // Scale 0-1 to 0-50
            for (int j = 0; j < barLength; j++) {
                System.out.print("█");
            }
            System.out.println();
        }
        System.out.println("================================================\n");
    }

    /**
     * Show KMeans elbow curve (console version)
     */
    public static void showKMeansElbowCurve(int[] kValues, double[] sseValues) {
        System.out.println("\n========== KMEANS ELBOW CURVE (K vs SSE) ==========");
        
        // Find max SSE for scaling
        double maxSSE = 0;
        for (double sse : sseValues) {
            if (sse > maxSSE) maxSSE = sse;
        }
        
        for (int i = 0; i < kValues.length; i++) {
            System.out.printf("  K=%2d  SSE=%10.2f  ", kValues[i], sseValues[i]);
            
            // ASCII line chart
            int barLength = (int) ((sseValues[i] / maxSSE) * 40);
            for (int j = 0; j < barLength; j++) {
                System.out.print("█");
            }
            System.out.println();
        }
        
        // Find elbow suggestion
        int suggestedK = findElbow(kValues, sseValues);
        System.out.println("\n  💡 Suggested K (elbow point): " + suggestedK);
        System.out.println("===================================================\n");
    }
    
    /**
     * Simple elbow detection
     */
    private static int findElbow(int[] kValues, double[] sseValues) {
        if (kValues.length < 3) return kValues[0];
        
        double maxGain = 0;
        int elbowIndex = 0;
        
        for (int i = 1; i < kValues.length - 1; i++) {
            double gain = (sseValues[i-1] - sseValues[i]) - (sseValues[i] - sseValues[i+1]);
            if (gain > maxGain) {
                maxGain = gain;
                elbowIndex = i;
            }
        }
        
        return kValues[elbowIndex];
    }

    /**
     * Show multiple metrics comparison (console version)
     */
    public static void showMetricsComparison(String[] modelNames, 
                                            double[] accuracy, 
                                            double[] precision, 
                                            double[] recall, 
                                            double[] f1) {
        System.out.println("\n========== COMPREHENSIVE MODEL METRICS ==========");
        System.out.printf("  %-30s %8s %8s %8s %8s%n", 
                         "Model", "Accuracy", "Precision", "Recall", "F1-Score");
        System.out.println("  " + "-".repeat(75));
        
        for (int i = 0; i < modelNames.length; i++) {
            System.out.printf("  %-30s %8.4f %8.4f %8.4f %8.4f%n",
                             modelNames[i], accuracy[i], precision[i], recall[i], f1[i]);
        }
        
        // Visual comparison
        System.out.println("\n  Visual Comparison (Accuracy):");
        for (int i = 0; i < modelNames.length; i++) {
            System.out.printf("  %-30s ", modelNames[i]);
            int barLength = (int) (accuracy[i] * 50);
            for (int j = 0; j < barLength; j++) {
                System.out.print("█");
            }
            System.out.printf(" %.2f%%%n", accuracy[i] * 100);
        }
        
        System.out.println("\n  Visual Comparison (F1-Score):");
        for (int i = 0; i < modelNames.length; i++) {
            System.out.printf("  %-30s ", modelNames[i]);
            int barLength = (int) (f1[i] * 50);
            for (int j = 0; j < barLength; j++) {
                System.out.print("█");
            }
            System.out.printf(" %.2f%%%n", f1[i] * 100);
        }
        
        System.out.println("=================================================\n");
    }
}
