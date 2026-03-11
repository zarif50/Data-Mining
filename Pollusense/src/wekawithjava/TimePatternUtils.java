
package wekawithjava;

import weka.core.Attribute;
import weka.core.Instances;

public class TimePatternUtils {

    public static void printHighPollutionTimePatterns(Instances raw, String datetimeCol, String categoryCol) {
        Attribute dt = raw.attribute(datetimeCol);
        Attribute cat = raw.attribute(categoryCol);
        if (dt == null || cat == null) {
            System.out.println("\n[TimePattern] datetime/category column missing. Skipping time analysis.");
            return;
        }

        int dtIdx = dt.index();
        int catIdx = cat.index();

        int[] totalByHour = new int[24];
        int[] highByHour  = new int[24];

        int[] totalByMonth = new int[12]; // 1..12
        int[] highByMonth  = new int[12];

        for (int i = 0; i < raw.numInstances(); i++) {
            String ds;
            try { ds = raw.instance(i).stringValue(dtIdx); }
            catch (Exception e) { ds = null; }

            String cs;
            try { cs = raw.instance(i).stringValue(catIdx); }
            catch (Exception e) { cs = null; }

            cs = (cs == null) ? "" : cs.trim().toLowerCase();
            boolean isHigh = cs.equals("high");

            // expected format: M/d/yyyy H:mm
            try {
                String[] parts = ds.split(" ");
                String[] mdY = parts[0].split("/");
                String[] hm = parts[1].split(":");

                int month = Integer.parseInt(mdY[0]); // 1..12
                int hour  = Integer.parseInt(hm[0]);  // 0..23

                if (hour >= 0 && hour < 24) {
                    totalByHour[hour]++;
                    if (isHigh) highByHour[hour]++;
                }
                if (month >= 1 && month <= 12) {
                    totalByMonth[month - 1]++;
                    if (isHigh) highByMonth[month - 1]++;
                }
            } catch (Exception ignore) {}
        }

        int bestHour = argMaxRate(highByHour, totalByHour);
        int bestMonth = argMaxRate(highByMonth, totalByMonth);

        System.out.println("\n=== Novelty: Time Pattern Analysis (Raw) ===");
        System.out.println("High pollution rate by hour (top 5):");
        printTopKRates(highByHour, totalByHour, 5, "hour");

        System.out.println("High pollution rate by month (top 3):");
        printTopKRates(highByMonth, totalByMonth, 3, "month");

        System.out.printf("Peak hour (highest high-pollution rate): %d:00%n", bestHour);
        System.out.printf("Peak month (highest high-pollution rate): %d%n", (bestMonth + 1));
    }

    private static int argMaxRate(int[] high, int[] total) {
        double best = -1;
        int bestIdx = 0;
        for (int i = 0; i < high.length; i++) {
            if (total[i] == 0) continue;
            double r = high[i] * 1.0 / total[i];
            if (r > best) {
                best = r;
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    private static void printTopKRates(int[] high, int[] total, int k, String label) {
        boolean[] used = new boolean[high.length];

        for (int t = 0; t < k; t++) {
            double best = -1;
            int bestIdx = -1;

            for (int i = 0; i < high.length; i++) {
                if (used[i] || total[i] == 0) continue;
                double r = high[i] * 1.0 / total[i];
                if (r > best) {
                    best = r;
                    bestIdx = i;
                }
            }

            if (bestIdx < 0) break;
            used[bestIdx] = true;

            double rate = high[bestIdx] * 100.0 / total[bestIdx];
            System.out.printf("  %s=%d -> high=%d / total=%d (%.2f%%)%n",
                    label, (label.equals("month") ? (bestIdx + 1) : bestIdx),
                    high[bestIdx], total[bestIdx], rate);
        }
    }
}