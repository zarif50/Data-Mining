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
        System.out.println("\n================ Supervised Learning (Stratified 10-fold CV + Class Weighting) ================");

        Classifier rfBase  = tunedRandomForest();
        Classifier j48Base = tunedJ48();
        Classifier smoBase = tunedSMO();

        Classifier rf  = makeCostSensitive(data, rfBase);
        Classifier j48 = makeCostSensitive(data, j48Base);
        Classifier smo = makeCostSensitive(data, smoBase);

        ModelResult r1 = evaluateStratified10Fold(data, rf,  "CostSensitive(RandomForest)");
        ModelResult r2 = evaluateStratified10Fold(data, j48, "CostSensitive(J48)");
        ModelResult r3 = evaluateStratified10Fold(data, smo, "CostSensitive(SMO)");

        ModelResult best = r1;
        if (r2.aucYes > best.aucYes) best = r2;
        if (r3.aucYes > best.aucYes) best = r3;

        System.out.println("\n=== Best model by ROC AUC(yes): " + best.modelName +
                " (AUC=" + String.format("%.4f", best.aucYes) + ") ===");

        String modelPath = "best_pollution_model.model";

        best.classifier.buildClassifier(data);

        SerializationHelper.write(modelPath, best.classifier);
        System.out.println("Saved best model: " + modelPath);

        Classifier loaded = (Classifier) SerializationHelper.read(modelPath);
        System.out.println("Loaded model: " + loaded.getClass().getSimpleName());

        double pred = loaded.classifyInstance(data.instance(0));
        System.out.println("Prediction for first instance: " + data.classAttribute().value((int) pred));
    }

    private static CostSensitiveClassifier makeCostSensitive(Instances data, Classifier base) throws Exception {
        int clsIdx = data.classIndex();
        int[] counts = new int[data.numClasses()];
        for (int i = 0; i < data.numInstances(); i++) {
            counts[(int) data.instance(i).value(clsIdx)]++;
        }

        int noIdx = data.classAttribute().indexOfValue("no");
        int yesIdx = data.classAttribute().indexOfValue("yes");
        if (noIdx < 0) noIdx = 0;
        if (yesIdx < 0) yesIdx = 1;

        double nNo = counts[noIdx];
        double nYes = counts[yesIdx];

        double ratio = (nNo == 0) ? 1.0 : (nYes / nNo);

        CostMatrix cm = new CostMatrix(2);
        cm.setElement(noIdx, noIdx, 0.0);
        cm.setElement(yesIdx, yesIdx, 0.0);

        cm.setElement(noIdx, yesIdx, ratio);
        cm.setElement(yesIdx, noIdx, 1.0);

        CostSensitiveClassifier cs = new CostSensitiveClassifier();
        cs.setClassifier(base);
        cs.setCostMatrix(cm);
        cs.setMinimizeExpectedCost(true);

        return cs;
    }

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
        int noIdx  = randData.classAttribute().indexOfValue("no");
        if (yesIdx < 0) yesIdx = 1;
        if (noIdx < 0) noIdx = 0;

        double acc = 1 - eval.errorRate();

        // ✅ Print BOTH classes
        double precYes = eval.precision(yesIdx);
        double recYes  = eval.recall(yesIdx);
        double f1Yes   = eval.fMeasure(yesIdx);
        double aucYes  = eval.areaUnderROC(yesIdx);

        double precNo = eval.precision(noIdx);
        double recNo  = eval.recall(noIdx);
        double f1No   = eval.fMeasure(noIdx);
        double aucNo  = eval.areaUnderROC(noIdx);

        System.out.printf("Accuracy: %.4f%n", acc);

        System.out.println("Class-wise metrics:");
        System.out.printf("  yes (High pollution) -> Precision: %.4f | Recall: %.4f | F1: %.4f | ROC AUC: %.4f%n",
                precYes, recYes, f1Yes, aucYes);
        System.out.printf("  no  (Moderate)      -> Precision: %.4f | Recall: %.4f | F1: %.4f | ROC AUC: %.4f%n",
                precNo, recNo, f1No, aucNo);

        System.out.println("Confusion Matrix [actual rows x predicted cols] (no, yes):");
        double[][] cm = eval.confusionMatrix();
        for (double[] row : cm) {
            System.out.printf("[ %8.0f %8.0f ]%n", row[0], row[1]);
        }

        System.out.println(eval.toSummaryString("Summary:\n", false));
        return new ModelResult(name, model, aucYes);
    }

    private static class ModelResult {
        String modelName;
        Classifier classifier;
        double aucYes;

        ModelResult(String modelName, Classifier classifier, double aucYes) {
            this.modelName = modelName;
            this.classifier = classifier;
            this.aucYes = aucYes;
        }
    }
}