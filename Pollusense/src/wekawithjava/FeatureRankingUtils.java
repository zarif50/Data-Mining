
package wekawithjava;

import weka.attributeSelection.InfoGainAttributeEval;
import weka.core.Attribute;
import weka.core.Instances;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

public class FeatureRankingUtils {

    private static class Pair {
        String name;
        double score;
        Pair(String n, double s) { name = n; score = s; }
    }

    // Print top-N attributes by InfoGain
    public static void printInfoGainRanking(Instances data, int topN) throws Exception {
        if (data.classIndex() < 0) {
            System.out.println("[InfoGain] Class index not set.");
            return;
        }

        InfoGainAttributeEval eval = new InfoGainAttributeEval();
        eval.buildEvaluator(data);

        List<Pair> list = new ArrayList<>();

        for (int i = 0; i < data.numAttributes(); i++) {
            if (i == data.classIndex()) continue;
            Attribute a = data.attribute(i);
            double score = eval.evaluateAttribute(i);
            list.add(new Pair(a.name(), score));
        }

        list.sort(Comparator.comparingDouble(p -> -p.score));

        System.out.println("\n=== Novelty: Feature Ranking (InfoGain) ===");
        System.out.println("Top attributes contributing to HighPollution prediction:");
        for (int i = 0; i < Math.min(topN, list.size()); i++) {
            Pair p = list.get(i);
            System.out.printf("%2d) %-18s -> InfoGain = %.6f%n", (i + 1), p.name, p.score);
        }
    }
}