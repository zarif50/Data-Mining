package wekawithjava;

import weka.core.Instances;
import weka.core.converters.CSVLoader;
import weka.core.converters.ArffSaver;

import java.io.File;

public class WekaWithJava {
    public static void main(String[] args) {
        try {
            // ✅ DO NOT change these file names
            String inputCSV  = "pollution_labeled_no_aqi.csv";
            String rawARFF   = "pollution_labeled_no_aqi_raw.arff";
            String finalARFF = "pollution_labeled_no_aqi_final.arff";

            // ---------------- (i) LOAD CSV ----------------
            Instances raw = loadCSV(inputCSV);
            System.out.println("Loaded " + raw.numInstances() + " rows, " + raw.numAttributes() + " attributes.");

            // ✅ Feedback: high vs moderate distribution + interpretation + suggestion
            ExplorerUtils.printPollutionCategoryBalance(raw);

            // ✅ Novelty: time pattern analysis (hour/month where high is frequent)
            TimePatternUtils.printHighPollutionTimePatterns(raw, "datetime", "Pollution Category");

            // Save raw ARFF
            saveARFF(raw, rawARFF);
            System.out.println("Saved raw ARFF: " + rawARFF);

            // ---------------- (ii) PREPROCESS + FEATURE ENGINEERING ----------------
            Instances data = Preprocessor.preparePollutionBinaryPipeline(raw);
            System.out.println("\nAfter preprocessing: " + data.numInstances() + " rows, " + data.numAttributes() + " attributes.");
            System.out.println("Class attribute: " + data.classAttribute().name());

            // Save final ARFF
            saveARFF(data, finalARFF);
            System.out.println("Saved final ARFF: " + finalARFF);

            // ---------------- (iii) EXPLORATORY ANALYSIS ----------------
            ExplorerUtils.printBasicStats(data);
            ExplorerUtils.printClassBalance(data);

            // ✅ Histogram (Novelty add-on)
            HistogramUtils.printNumericHistogram(data, "NO2", 10);
            HistogramUtils.printNumericHistogram(data, "CO", 10);
            HistogramUtils.printNumericHistogram(data, "WeatherIndex", 10);

            // ✅ Novelty: InfoGain feature ranking
            FeatureRankingUtils.printInfoGainRanking(data, 12);

            // ---------------- (iv) SUPERVISED LEARNING ----------------
            ClassifierRunner.compareThreeModelsAdvanced_WithSMOTE(data);

            // ---------------- (v) UNSUPERVISED LEARNING ----------------
            ClusteringRunner.runKMeansAndEMWithClassProfile(data, 2, 10);

            // ---------------- (vi) ASSOCIATION RULE MINING (RAW SCALE) ----------------
            AssociationRunner.mineTwoRuleSets(raw);

        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    private static Instances loadCSV(String csvFile) throws Exception {
        CSVLoader loader = new CSVLoader();
        loader.setSource(new File(csvFile));
        return loader.getDataSet();
    }

    private static void saveARFF(Instances data, String outFile) throws Exception {
        ArffSaver saver = new ArffSaver();
        saver.setInstances(data);
        saver.setFile(new File(outFile));
        saver.writeBatch();
    }
}