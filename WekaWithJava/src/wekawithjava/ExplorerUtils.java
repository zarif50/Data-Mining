package wekawithjava;

import weka.core.*;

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
        System.out.println("\n=== Class Balance ===");
        int cls = data.classIndex();
        int[] c = new int[data.numClasses()];
        for (int i = 0; i < data.numInstances(); i++) {
            c[(int) data.instance(i).value(cls)]++;
        }
        for (int i = 0; i < c.length; i++) {
            System.out.println(data.classAttribute().value(i) + " = " + c[i]);
        }
    }
}
