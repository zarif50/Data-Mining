package wekawithjava;

import weka.classifiers.Classifier;
import weka.classifiers.evaluation.Evaluation;

import weka.classifiers.trees.RandomForest;
import weka.classifiers.trees.J48;
import weka.classifiers.functions.SMO;

import weka.classifiers.meta.CostSensitiveClassifier;

import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.classifiers.CostMatrix;

import java.util.Random;

public class ClassifierRunner {

    public static void compareThreeModelsAdvanced_WithSMOTE(Instances data) throws Exception {
        // NOTE: keeping SAME method name so WekaWithJava.java doesn't need change
        System.out.println("\n================ Supervised Learning (Stratified 10-fold CV + Class Weighting) ================");

        // -------- Build base models --------
        Classifier rfBase  = tunedRandomForest();
        Classifier j48Base = tunedJ48();
        Classifier smoBase = tunedSMO();

        // -------- Wrap them with cost-sensitive (imbalance handling) --------
        Classifier rf  = makeCostSensitive(data, rfBase);
        Classifier j48 = makeCostSensitive(data, j48Base);
        Classifier smo = makeCostSensitive(data, smoBase);

        // Evaluate and choose best by ROC AUC(yes)
        ModelResult r1 = evaluateStratified10Fold(data, rf,  "CostSensitive(RandomForest)");
        ModelResult r2 = evaluateStratified10Fold(data, j48, "CostSensitive(J48)");
        ModelResult r3 = evaluateStratified10Fold(data, smo, "CostSensitive(SMO)");

        ModelResult best = r1;
        if (r2.aucYes > best.aucYes) best = r2;
        if (r3.aucYes > best.aucYes) best = r3;

        System.out.println("\n=== Best model by ROC AUC(yes): " + best.modelName +
                " (AUC=" + String.format("%.4f", best.aucYes) + ") ===");

        // -------- Model persistence (required) --------
        String modelPath = "best_pollution_model.model";

        // train best on full dataset
        best.classifier.buildClassifier(data);

        // save
        SerializationHelper.write(modelPath, best.classifier);
        System.out.println("Saved best model: " + modelPath);

        // load
        Classifier loaded = (Classifier) SerializationHelper.read(modelPath);
        System.out.println("Loaded model: " + loaded.getClass().getSimpleName());

        // predict one instance (demo)
        double pred = loaded.classifyInstance(data.instance(0));
        System.out.println("Prediction for first instance: " + data.classAttribute().value((int) pred));
        
        // 🎨 NEW: Visualize model comparison
        visualizeModelResults(r1, r2, r3);
    }
    
    // 🎨 NEW: Visualize model comparison results
    public static void visualizeModelResults(ModelResult r1, ModelResult r2, ModelResult r3) {
        String[] names = {
            r1.modelName,
            r2.modelName,
            r3.modelName
        };
        
        double[] aucs = {
            r1.aucYes,
            r2.aucYes,
            r3.aucYes
        };
        
        double[] accuracies = {
            r1.accuracy,
            r2.accuracy,
            r3.accuracy
        };
        
        double[] precisions = {
            r1.precision,
            r2.precision,
            r3.precision
        };
        
        double[] recalls = {
            r1.recall,
            r2.recall,
            r3.recall
        };
        
        double[] f1Scores = {
            r1.f1Score,
            r2.f1Score,
            r3.f1Score
        };
        
        // Show ROC AUC comparison chart
        ChartUtils.showModelComparison(names, aucs);
        
        // Show comprehensive metrics comparison
        ChartUtils.showMetricsComparison(names, accuracies, precisions, recalls, f1Scores);
        
        System.out.println("\n🎨 Model comparison charts displayed!");
    }

    // ---------------- Create CostSensitiveClassifier using class distribution ----------------
    private static CostSensitiveClassifier makeCostSensitive(Instances data, Classifier base) throws Exception {

        // Get class counts
        int clsIdx = data.classIndex();
        int[] counts = new int[data.numClasses()];
        for (int i = 0; i < data.numInstances(); i++) {
            counts[(int) data.instance(i).value(clsIdx)]++;
        }

        // Assume class values are {no, yes}
        int noIdx = data.classAttribute().indexOfValue("no");
        int yesIdx = data.classAttribute().indexOfValue("yes");
        if (noIdx < 0) noIdx = 0;
        if (yesIdx < 0) yesIdx = 1;

        double nNo = counts[noIdx];
        double nYes = counts[yesIdx];

        // We want to penalize misclassifying minority (no) more
        // Cost(no->yes) should be higher than Cost(yes->no)
        // ratio ≈ nYes/nNo
        double ratio = (nNo == 0) ? 1.0 : (nYes / nNo);

        // Build cost matrix:
        // rows = actual, cols = predicted
        // correct = 0
        CostMatrix cm = new CostMatrix(2);
        cm.setElement(noIdx, noIdx, 0.0);
        cm.setElement(yesIdx, yesIdx, 0.0);

        // misclass costs
        // actual NO predicted YES -> higher cost
        cm.setElement(noIdx, yesIdx, ratio);

        // actual YES predicted NO -> lower cost (1)
        cm.setElement(yesIdx, noIdx, 1.0);

        CostSensitiveClassifier cs = new CostSensitiveClassifier();
        cs.setClassifier(base);
        cs.setCostMatrix(cm);

        // IMPORTANT: use reweighting (stable)
        cs.setMinimizeExpectedCost(true);

        return cs;
    }

    // ---------------- Tuned models ----------------
    private static RandomForest tunedRandomForest() {
        RandomForest rf = new RandomForest();
        rf.setNumIterations(300);
        rf.setNumExecutionSlots(Runtime.getRuntime().availableProcessors());
        rf.setMaxDepth(0);
        return rf;
    }

    private static J48 tunedJ48() {
        J48 j = new J48();
        j.setUnpruned(false);
        j.setConfidenceFactor(0.15f);
        j.setMinNumObj(5);
        return j;
    }

    private static SMO tunedSMO() {
        return new SMO();
    }

    // ---------------- Stratified 10-fold evaluation ----------------
    private static ModelResult evaluateStratified10Fold(Instances data, Classifier model, String name) throws Exception {

        Instances randData = new Instances(data);
        Random rand = new Random(1);

        randData.randomize(rand);
        if (randData.classAttribute().isNominal()) {
            randData.stratify(10);
        }

        Evaluation eval = new Evaluation(randData);
        eval.crossValidateModel(model, randData, 10, rand);

        System.out.println("\n--- " + name + " ---");

        int yesIdx = randData.classAttribute().indexOfValue("yes");
        if (yesIdx < 0) yesIdx = 1;

        double acc = 1 - eval.errorRate();
        double prec = eval.precision(yesIdx);
        double rec = eval.recall(yesIdx);
        double f1 = eval.fMeasure(yesIdx);
        double auc = eval.areaUnderROC(yesIdx);

        System.out.printf("Accuracy: %.4f%n", acc);
        System.out.printf("Precision(yes): %.4f%n", prec);
        System.out.printf("Recall(yes): %.4f%n", rec);
        System.out.printf("F1(yes): %.4f%n", f1);
        System.out.printf("ROC AUC(yes): %.4f%n", auc);

        System.out.println("Confusion Matrix [actual rows x predicted cols]:");
        double[][] cm = eval.confusionMatrix();
        for (double[] row : cm) {
            System.out.printf("[ %8.0f %8.0f ]%n", row[0], row[1]);
        }

        System.out.println(eval.toSummaryString("Summary:\n", false));
        
        // 🎨 MODIFIED: Return extended ModelResult with all metrics
        return new ModelResult(name, model, auc, acc, prec, rec, f1);
    }

    // 🎨 MODIFIED: Extended ModelResult class to store all metrics
    private static class ModelResult {
        String modelName;
        Classifier classifier;
        double aucYes;
        double accuracy;
        double precision;
        double recall;
        double f1Score;

        ModelResult(String modelName, Classifier classifier, double aucYes, 
                   double accuracy, double precision, double recall, double f1Score) {
            this.modelName = modelName;
            this.classifier = classifier;
            this.aucYes = aucYes;
            this.accuracy = accuracy;
            this.precision = precision;
            this.recall = recall;
            this.f1Score = f1Score;
        }
    }
}