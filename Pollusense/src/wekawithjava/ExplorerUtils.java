package wekawithjava;

import weka.core.Attribute;
import weka.core.Instances;

public class ExplorerUtils {

    public static void printBasicStats(Instances data) {
        System.out.println("\n=== Exploratory Analysis: Basic Stats (mean/std) ===");
        for (int i = 0; i < data.numAttributes(); i++) {
            if (i == data.classIndex()) continue;
            Attribute a = data.attribute(i);
            if (a.isNumeric()) {
                double mean = data.meanOrMode(i);
                double var = data.variance(i);
                double std = Math.sqrt(Math.max(var, 0));
                System.out.printf("%s -> mean=%.4f, std=%.4f%n", a.name(), mean, std);
            }
        }
    }

    public static void printClassBalance(Instances data) {
        System.out.println("\n=== Class Balance (HighPollution) ===");
        int cls = data.classIndex();
        int[] c = new int[data.numClasses()];
        for (int i = 0; i < data.numInstances(); i++) {
            c[(int) data.instance(i).value(cls)]++;
        }
        for (int i = 0; i < c.length; i++) {
            System.out.println(data.classAttribute().value(i) + " = " + c[i]);
        }
    }

    // ✅ FULL FEEDBACK: High/Moderate count + percentage + interpretation + suggestions
    public static void printPollutionCategoryBalance(Instances raw) {
        Attribute cat = raw.attribute("Pollution Category");
        if (cat == null) {
            System.out.println("\n[INFO] 'Pollution Category' column not found in raw dataset.");
            return;
        }

        int idx = cat.index();
        int high = 0, moderate = 0, low = 0, other = 0;

        for (int i = 0; i < raw.numInstances(); i++) {
            String s;
            try {
                s = raw.instance(i).stringValue(idx);
            } catch (Exception e) {
                s = raw.instance(i).toString(idx);
            }

            s = (s == null) ? "" : s.trim().toLowerCase();

            // handle common labels
            if (s.equals("high")) high++;
            else if (s.equals("moderate")) moderate++;
            else if (s.equals("low")) low++;
            else other++;
        }

        int total = raw.numInstances();
        double pHigh = (total == 0) ? 0 : (high * 100.0 / total);
        double pMod  = (total == 0) ? 0 : (moderate * 100.0 / total);
        double pLow  = (total == 0) ? 0 : (low * 100.0 / total);

        System.out.println("\n=== Feedback: Pollution Category Balance (raw) ===");
        System.out.println("Total rows = " + total);
        System.out.println("high = " + high + " (" + String.format("%.2f", pHigh) + "%)");
        System.out.println("moderate = " + moderate + " (" + String.format("%.2f", pMod) + "%)");
        if (low > 0) {
            System.out.println("low = " + low + " (" + String.format("%.2f", pLow) + "%)");
        }
        if (other > 0) {
            System.out.println("other/unknown = " + other);
        }

        // Mapping explanation (binary label creation)
        System.out.println("Mapping used: high -> HighPollution=yes, moderate/low -> HighPollution=no");

        // ✅ Interpretation
        System.out.println("\n--- Interpretation ---");
        if (high > moderate && high > low) {
            System.out.println("Dataset indicates MORE high-pollution conditions overall.");
        } else if (moderate > high && moderate > low) {
            System.out.println("Dataset indicates MORE moderate-pollution conditions overall.");
        } else if (low > high && low > moderate) {
            System.out.println("Dataset indicates MORE low-pollution conditions overall.");
        } else {
            System.out.println("Dataset shows MIXED pollution levels (no single category dominates).");
        }

        // ✅ Balance check (useful for ML discussion)
        System.out.println("\n--- ML Note (Class Distribution) ---");
        double imbalanceGap = Math.abs(pHigh - pMod);
        if (imbalanceGap <= 5.0) {
            System.out.println("Classes are approximately BALANCED (high vs moderate difference <= 5%).");
        } else {
            System.out.println("Classes are IMBALANCED (high vs moderate difference > 5%). Consider class weighting/SMOTE if needed.");
        }

        // ✅ Suggestion / action (short, report-friendly)
        System.out.println("\n--- Suggested Actions (Contextual) ---");
        if (pHigh >= 50.0) {
            System.out.println("High pollution appears frequent. Suggested: strengthen emission control, traffic regulation, and public health alerts.");
        } else if (pHigh >= 25.0) {
            System.out.println("High pollution appears moderate in frequency. Suggested: continuous monitoring + targeted interventions during peak hours/seasons.");
        } else {
            System.out.println("High pollution appears relatively low in frequency. Suggested: maintain monitoring and preventive policies.");
        }
    }
}