
package wekawithjava;

import weka.core.Attribute;
import weka.core.Instance;
import weka.core.Instances;

public class HistogramUtils {

    public static void printNumericHistogram(Instances data, String attrName, int bins) {
        Attribute a = data.attribute(attrName);
        if (a == null || !a.isNumeric()) {
            System.out.println("[Histogram] Attribute not found or not numeric: " + attrName);
            return;
        }

        int idx = a.index();

        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;

        for (int i = 0; i < data.numInstances(); i++) {
            Instance inst = data.instance(i);
            if (inst.isMissing(idx)) continue;
            double v = inst.value(idx);
            if (v < min) min = v;
            if (v > max) max = v;
        }

        if (!Double.isFinite(min) || !Double.isFinite(max) || min == max) {
            System.out.println("[Histogram] Not enough variation for: " + attrName);
            return;
        }

        int[] counts = new int[bins];
        double width = (max - min) / bins;

        for (int i = 0; i < data.numInstances(); i++) {
            Instance inst = data.instance(i);
            if (inst.isMissing(idx)) continue;
            double v = inst.value(idx);

            int b = (int) ((v - min) / width);
            if (b == bins) b = bins - 1;
            counts[b]++;
        }

        System.out.println("\n=== Histogram: " + attrName + " (bins=" + bins + ") ===");
        System.out.printf("Range: [%.4f, %.4f]%n", min, max);

        int maxCount = 0;
        for (int c : counts) maxCount = Math.max(maxCount, c);

        for (int i = 0; i < bins; i++) {
            double left = min + i * width;
            double right = left + width;
            int c = counts[i];

            int barLen = (maxCount == 0) ? 0 : (int) Math.round(40.0 * c / maxCount);
            StringBuilder bar = new StringBuilder();
            for (int k = 0; k < barLen; k++) bar.append("#");

            System.out.printf("[%.3f - %.3f] : %4d %s%n", left, right, c, bar);
        }
    }
}