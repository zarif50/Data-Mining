package wekawithjava;

import weka.core.*;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.*;

import java.util.*;

public class Preprocessor {

    // ---------------- BASIC PREPROCESSING ----------------
    public static Instances normalize(Instances data) throws Exception {
        Normalize filter = new Normalize();
        filter.setInputFormat(data);
        return Filter.useFilter(data, filter);
    }

    public static Instances standardize(Instances data) throws Exception {
        Standardize filter = new Standardize();
        filter.setInputFormat(data);
        return Filter.useFilter(data, filter);
    }

    public static Instances replaceMissingValues(Instances data) throws Exception {
        ReplaceMissingValues f = new ReplaceMissingValues();
        f.setInputFormat(data);
        Instances out = Filter.useFilter(data, f);
        return out;
    }

    public static Instances stringToNominalIfNeeded(Instances data) throws Exception {
        // Converts string attributes to nominal (Apriori/SMO often prefer nominal for categorical)
        StringToNominal stn = new StringToNominal();
        stn.setAttributeRange("first-last");
        stn.setInputFormat(data);
        return Filter.useFilter(data, stn);
    }

    // ---------------- MAIN PIPELINE (PROJECT) ----------------
    public static Instances preparePollutionBinaryPipeline(Instances raw) throws Exception {
        Instances data = new Instances(raw);

        // 1) Convert strings -> nominal (safe)
        data = stringToNominalIfNeeded(data);

        // 2) Create binary class from "Pollution Category" => HighPollution {no, yes}
        data = buildBinaryClassFromPollutionCategory(data, "Pollution Category", "HighPollution");

        // 3) Extract datetime parts if exists (hour/month/dayOfWeek), then remove datetime
        if (data.attribute("datetime") != null) {
            data = addDateTimeParts(data, "datetime");
            data = removeByName(data, "datetime");
        }

        // 4) Replace missing values
        data = replaceMissingValues(data);

        // 5) Feature engineering (advanced)
        data = addPollutantLoadIndex(data);   // PLI
        data = addPMRatio(data);              // PM2.5/PM10
        data = addWeatherIndex(data);         // (Temp*Humidity)/(Wind+1)
        data = addStagnantAirFlag(data);      // Wind<5 & Humidity>60
        data = addLowPressureFlag(data);      // Pressure<1010
        data = addPM25xHumidity(data);        // interaction term

        // 6) Standardize numeric features (good for SMO, clustering)
        data = standardize(data);

        // 7) Ensure class is last
        data.setClassIndex(data.attribute("HighPollution").index());
        data = moveClassToLast(data);

        return data;
    }

    // ---------------- HELPERS ----------------
    public static Instances removeByName(Instances data, String attrName) throws Exception {
        Attribute a = data.attribute(attrName);
        if (a == null) return data;

        Remove r = new Remove();
        r.setAttributeIndices("" + (a.index() + 1)); // 1-based
        r.setInputFormat(data);
        Instances out = Filter.useFilter(data, r);

        // reset class if exists
        if (out.attribute("HighPollution") != null)
            out.setClassIndex(out.attribute("HighPollution").index());
        return out;
    }

    public static Instances moveClassToLast(Instances data) throws Exception {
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

    // ---------------- BINARY CLASS CREATION ----------------
    public static Instances buildBinaryClassFromPollutionCategory(Instances data,
                                                                  String originalLabel,
                                                                  String newClassName) throws Exception {
        Attribute orig = data.attribute(originalLabel);
        if (orig == null) throw new IllegalArgumentException("Missing label column: " + originalLabel);

        // Create {no, yes}
        ArrayList<String> vals = new ArrayList<>(Arrays.asList("no", "yes"));
        Attribute clsAttr = new Attribute(newClassName, vals);

        Instances newData = new Instances(data);
        newData.insertAttributeAt(clsAttr, newData.numAttributes());

        int origIdx = newData.attribute(originalLabel).index();
        int clsIdx  = newData.attribute(newClassName).index();

        for (int i = 0; i < newData.numInstances(); i++) {
            Instance inst = newData.instance(i);

            String s;
            if (orig.isNominal()) s = inst.stringValue(origIdx);
            else s = inst.toString(origIdx);

            s = (s == null) ? "" : s.trim().toLowerCase();
            // High => yes, Low/Moderate => no
            String mapped = s.equals("high") ? "yes" : "no";
            inst.setValue(clsIdx, mapped);
        }

        // Remove original label column
        newData = removeByName(newData, originalLabel);

        newData.setClassIndex(newData.attribute(newClassName).index());
        return newData;
    }

    // ---------------- DATETIME FEATURES ----------------
    public static Instances addDateTimeParts(Instances data, String dtAttrName) throws Exception {
        Attribute dt = data.attribute(dtAttrName);
        if (dt == null) return data;

        Instances newData = new Instances(data);
        int classIndex = newData.classIndex();
        if (classIndex < 0) classIndex = newData.numAttributes() - 1;

        Attribute hour = new Attribute("hour");
        Attribute month = new Attribute("month");
        Attribute dow = new Attribute("dayOfWeek");

        // Insert before class
        newData.insertAttributeAt(hour, classIndex);
        newData.insertAttributeAt(month, classIndex + 1);
        newData.insertAttributeAt(dow, classIndex + 2);

        int dtIdx = newData.attribute(dtAttrName).index();
        int hourIdx = newData.attribute("hour").index();
        int monthIdx = newData.attribute("month").index();
        int dowIdx = newData.attribute("dayOfWeek").index();

        for (int i = 0; i < newData.numInstances(); i++) {
            String v;
            try {
                v = newData.instance(i).stringValue(dtIdx);
            } catch (Exception e) {
                v = null;
            }

            try {
                // Expected format: M/d/yyyy H:mm  (as you used earlier)
                String[] parts = v.split(" ");
                String[] mdY = parts[0].split("/");
                String[] hm = parts[1].split(":");

                int m = Integer.parseInt(mdY[0]);
                int d = Integer.parseInt(mdY[1]);
                int y = Integer.parseInt(mdY[2]);
                int h = Integer.parseInt(hm[0]);

                Calendar cal = Calendar.getInstance(TimeZone.getTimeZone("UTC"));
                cal.set(y, m - 1, d);
                int dayOfWeek = cal.get(Calendar.DAY_OF_WEEK);

                newData.instance(i).setValue(hourIdx, h);
                newData.instance(i).setValue(monthIdx, m);
                newData.instance(i).setValue(dowIdx, dayOfWeek);

            } catch (Exception ex) {
                newData.instance(i).setMissing(hourIdx);
                newData.instance(i).setMissing(monthIdx);
                newData.instance(i).setMissing(dowIdx);
            }
        }

        if (newData.attribute("HighPollution") != null)
            newData.setClassIndex(newData.attribute("HighPollution").index());

        return newData;
    }

    // ---------------- FEATURE ENGINEERING ----------------
    public static Instances addPollutantLoadIndex(Instances data) {
        String[] cols = {"PM2.5", "PM10", "O3", "NO2", "SO2", "CO"};
        for (String c : cols) if (data.attribute(c) == null) return data;
        if (data.attribute("PLI") != null) return data;

        Instances newData = new Instances(data);
        int classIndex = newData.classIndex();
        if (classIndex < 0) classIndex = newData.numAttributes() - 1;

        newData.insertAttributeAt(new Attribute("PLI"), classIndex);
        int pliIdx = newData.attribute("PLI").index();

        int[] idx = Arrays.stream(cols).mapToInt(c -> newData.attribute(c).index()).toArray();

        for (int i = 0; i < newData.numInstances(); i++) {
            double sum = 0;
            for (int j : idx) sum += newData.instance(i).value(j);
            newData.instance(i).setValue(pliIdx, sum);
        }

        if (newData.attribute("HighPollution") != null) newData.setClassIndex(newData.attribute("HighPollution").index());
        return newData;
    }

    public static Instances addPMRatio(Instances data) {
        if (data.attribute("PM2.5") == null || data.attribute("PM10") == null) return data;
        if (data.attribute("PM_Ratio") != null) return data;

        Instances newData = new Instances(data);
        int classIndex = newData.classIndex();
        if (classIndex < 0) classIndex = newData.numAttributes() - 1;

        newData.insertAttributeAt(new Attribute("PM_Ratio"), classIndex);

        int pm25 = newData.attribute("PM2.5").index();
        int pm10 = newData.attribute("PM10").index();
        int out = newData.attribute("PM_Ratio").index();

        for (int i = 0; i < newData.numInstances(); i++) {
            double a = newData.instance(i).value(pm25);
            double b = newData.instance(i).value(pm10);
            newData.instance(i).setValue(out, b == 0 ? 0 : a / b);
        }

        if (newData.attribute("HighPollution") != null) newData.setClassIndex(newData.attribute("HighPollution").index());
        return newData;
    }

    public static Instances addWeatherIndex(Instances data) {
        if (data.attribute("Temperature") == null || data.attribute("Humidity") == null || data.attribute("Wind_Speed") == null)
            return data;
        if (data.attribute("WeatherIndex") != null) return data;

        Instances newData = new Instances(data);
        int classIndex = newData.classIndex();
        if (classIndex < 0) classIndex = newData.numAttributes() - 1;

        newData.insertAttributeAt(new Attribute("WeatherIndex"), classIndex);

        int t = newData.attribute("Temperature").index();
        int h = newData.attribute("Humidity").index();
        int w = newData.attribute("Wind_Speed").index();
        int out = newData.attribute("WeatherIndex").index();

        for (int i = 0; i < newData.numInstances(); i++) {
            double wi = (newData.instance(i).value(t) * newData.instance(i).value(h)) / (newData.instance(i).value(w) + 1.0);
            newData.instance(i).setValue(out, wi);
        }

        if (newData.attribute("HighPollution") != null) newData.setClassIndex(newData.attribute("HighPollution").index());
        return newData;
    }

    public static Instances addStagnantAirFlag(Instances data) {
        if (data.attribute("Wind_Speed") == null || data.attribute("Humidity") == null) return data;
        if (data.attribute("StagnantAir") != null) return data;

        Instances newData = new Instances(data);
        int classIndex = newData.classIndex();
        if (classIndex < 0) classIndex = newData.numAttributes() - 1;

        ArrayList<String> vals = new ArrayList<>(Arrays.asList("0", "1"));
        Attribute flag = new Attribute("StagnantAir", vals);

        newData.insertAttributeAt(flag, classIndex);

        int wind = newData.attribute("Wind_Speed").index();
        int hum = newData.attribute("Humidity").index();
        int out = newData.attribute("StagnantAir").index();

        for (int i = 0; i < newData.numInstances(); i++) {
            double w = newData.instance(i).value(wind);
            double h = newData.instance(i).value(hum);
            newData.instance(i).setValue(out, (w < 5.0 && h > 60.0) ? "1" : "0");
        }

        if (newData.attribute("HighPollution") != null) newData.setClassIndex(newData.attribute("HighPollution").index());
        return newData;
    }

    public static Instances addLowPressureFlag(Instances data) {
        if (data.attribute("Pressure") == null) return data;
        if (data.attribute("LowPressureFlag") != null) return data;

        Instances newData = new Instances(data);
        int classIndex = newData.classIndex();
        if (classIndex < 0) classIndex = newData.numAttributes() - 1;

        ArrayList<String> vals = new ArrayList<>(Arrays.asList("0", "1"));
        Attribute flag = new Attribute("LowPressureFlag", vals);

        newData.insertAttributeAt(flag, classIndex);

        int p = newData.attribute("Pressure").index();
        int out = newData.attribute("LowPressureFlag").index();

        for (int i = 0; i < newData.numInstances(); i++) {
            double pv = newData.instance(i).value(p);
            newData.instance(i).setValue(out, pv < 1010.0 ? "1" : "0");
        }

        if (newData.attribute("HighPollution") != null) newData.setClassIndex(newData.attribute("HighPollution").index());
        return newData;
    }

    public static Instances addPM25xHumidity(Instances data) {
        if (data.attribute("PM2.5") == null || data.attribute("Humidity") == null) return data;
        if (data.attribute("PM25xHumidity") != null) return data;

        Instances newData = new Instances(data);
        int classIndex = newData.classIndex();
        if (classIndex < 0) classIndex = newData.numAttributes() - 1;

        newData.insertAttributeAt(new Attribute("PM25xHumidity"), classIndex);

        int pm25 = newData.attribute("PM2.5").index();
        int hum = newData.attribute("Humidity").index();
        int out = newData.attribute("PM25xHumidity").index();

        for (int i = 0; i < newData.numInstances(); i++) {
            double v = newData.instance(i).value(pm25) * newData.instance(i).value(hum);
            newData.instance(i).setValue(out, v);
        }

        if (newData.attribute("HighPollution") != null) newData.setClassIndex(newData.attribute("HighPollution").index());
        return newData;
    }
}
