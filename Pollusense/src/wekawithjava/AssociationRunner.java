package wekawithjava;

import weka.associations.Apriori;
import weka.core.*;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.Remove;
import weka.filters.unsupervised.attribute.StringToNominal;
import weka.filters.unsupervised.attribute.Reorder;

import java.util.*;

public class AssociationRunner {

    public static void mineTwoRuleSets(Instances raw) throws Exception {
        System.out.println("\n================ Association Rule Mining ================");

        Instances assoc = buildAssociationDataset_RAW(raw);

        // (A) General associations among bins (no class)
        Instances general = removeClass(assoc);
        runApriori("General Associations (RAW thresholds)", general, 0.10, 0.70, 20);

        // (B) Class-association rules: bins => HighPollution
        runApriori("Class-Association Rules (predict HighPollution)", assoc, 0.05, 0.75, 25);
    }

    private static Instances buildAssociationDataset_RAW(Instances raw) throws Exception {
        Instances d = new Instances(raw);

        // Convert string -> nominal if needed
        StringToNominal stn = new StringToNominal();
        stn.setAttributeRange("first-last");
        stn.setInputFormat(d);
        d = Filter.useFilter(d, stn);

        // Create HighPollution from Pollution Category if needed
        if (d.attribute("HighPollution") == null) {
            d = createHighPollutionFromCategory(d, "Pollution Category");
        }

        // Set class
        d.setClassIndex(d.attribute("HighPollution").index());

        // Create bins using YOUR table thresholds (RAW scale)
        d = addBin(d, "PM2.5", 60, 120);
        d = addBin(d, "PM10", 100, 250);
        d = addBin(d, "O3", 50, 100);
        d = addBin(d, "NO2", 40, 80);
        d = addBin(d, "SO2", 40, 80);
        d = addBin(d, "CO", 1, 2);

        // Keep only BINs + class
        List<String> keep = Arrays.asList(
                "PM2.5_BIN", "PM10_BIN", "O3_BIN", "NO2_BIN", "SO2_BIN", "CO_BIN",
                "HighPollution"
        );
        d = keepOnlyByNames(d, keep);

        // Move class to last
        d.setClassIndex(d.attribute("HighPollution").index());
        d = moveClassToLast(d);

        return d;
    }

    private static Instances createHighPollutionFromCategory(Instances data, String catName) throws Exception {
        Attribute cat = data.attribute(catName);
        if (cat == null) throw new IllegalArgumentException("Missing column: " + catName);

        ArrayList<String> vals = new ArrayList<>(Arrays.asList("no", "yes"));
        Attribute cls = new Attribute("HighPollution", vals);

        Instances d = new Instances(data);
        d.insertAttributeAt(cls, d.numAttributes());

        int catIdx = d.attribute(catName).index();
        int clsIdx = d.attribute("HighPollution").index();

        for (int i = 0; i < d.numInstances(); i++) {
            String s = d.instance(i).stringValue(catIdx);
            s = (s == null) ? "" : s.trim().toLowerCase();
            d.instance(i).setValue(clsIdx, s.equals("high") ? "yes" : "no");
        }

        // Optional: remove original category to avoid trivial rules
        d = removeByName(d, catName);
        return d;
    }

    private static Instances addBin(Instances data, String attrName, double lowCut, double highCut) {
        Attribute a = data.attribute(attrName);
        if (a == null || !a.isNumeric()) return data;

        String binName = attrName + "_BIN";
        if (data.attribute(binName) != null) return data;

        ArrayList<String> vals = new ArrayList<>(Arrays.asList("low", "moderate", "high"));
        Attribute b = new Attribute(binName, vals);

        Instances newData = new Instances(data);
        int classIndex = newData.classIndex();
        int idx = newData.attribute(attrName).index();

        newData.insertAttributeAt(b, idx + 1);
        int bIdx = newData.attribute(binName).index();

        for (int i = 0; i < newData.numInstances(); i++) {
            double v = newData.instance(i).value(idx);
            String label = (v <= lowCut) ? "low" : (v <= highCut) ? "moderate" : "high";
            newData.instance(i).setValue(bIdx, label);
        }

        if (classIndex >= 0 && classIndex > idx) newData.setClassIndex(classIndex + 1);
        return newData;
    }

    private static void runApriori(String title, Instances data, double minSupport, double minConfidence, int numRules) throws Exception {
        System.out.println("\n--- " + title + " ---");

        Apriori ap = new Apriori();
        ap.setLowerBoundMinSupport(minSupport);
        ap.setMinMetric(minConfidence);
        ap.setNumRules(numRules);

        // Speed control
        ap.setDelta(0.05);

        ap.buildAssociations(data);

        System.out.println(ap);
        System.out.println("Rules generated: " + ap.getAssociationRules().getRules().size());
        System.out.println("NOTE: Apriori prints lift in each rule line (lift:(...))");
    }

    private static Instances removeClass(Instances data) throws Exception {
        Remove r = new Remove();
        r.setAttributeIndices("" + (data.classIndex() + 1));
        r.setInputFormat(data);
        Instances out = Filter.useFilter(data, r);
        out.setClassIndex(-1);
        return out;
    }

    private static Instances keepOnlyByNames(Instances data, List<String> keepNames) throws Exception {
        Set<String> keep = new HashSet<>(keepNames);

        List<Integer> removeIdx = new ArrayList<>();
        for (int i = 0; i < data.numAttributes(); i++) {
            if (!keep.contains(data.attribute(i).name())) removeIdx.add(i + 1);
        }

        if (removeIdx.isEmpty()) return data;

        Remove r = new Remove();
        r.setAttributeIndices(join(removeIdx));
        r.setInputFormat(data);
        Instances out = Filter.useFilter(data, r);

        if (out.attribute("HighPollution") != null)
            out.setClassIndex(out.attribute("HighPollution").index());

        return out;
    }

    private static Instances removeByName(Instances data, String name) throws Exception {
        Attribute a = data.attribute(name);
        if (a == null) return data;

        Remove r = new Remove();
        r.setAttributeIndices("" + (a.index() + 1));
        r.setInputFormat(data);
        return Filter.useFilter(data, r);
    }

    private static Instances moveClassToLast(Instances data) throws Exception {
        int cls = data.classIndex();
        if (cls < 0) return data;
        if (cls == data.numAttributes() - 1) return data;

        Reorder reorder = new Reorder();

        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < data.numAttributes(); i++) {
            if (i == cls) continue;
            if (sb.length() > 0) sb.append(",");
            sb.append(i + 1);
        }
        sb.append(",").append(cls + 1);

        reorder.setAttributeIndices(sb.toString());
        reorder.setInputFormat(data);

        Instances out = Filter.useFilter(data, reorder);
        out.setClassIndex(out.numAttributes() - 1);
        return out;
    }

    private static String join(List<Integer> idx) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < idx.size(); i++) {
            if (i > 0) sb.append(",");
            sb.append(idx.get(i));
        }
        return sb.toString();
    }
}
