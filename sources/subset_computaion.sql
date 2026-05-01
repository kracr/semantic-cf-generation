WITH cohort AS (
  -- 1. Using 'admittime' as shown in your icustay_detail schema
  SELECT 
    subject_id, hadm_id, stay_id, gender, 
    admission_age AS age, 
    admittime
  FROM `physionet-data.mimiciv_3_1_derived.icustay_detail`
  WHERE admission_age >= 18 
    AND los_hospital >= 3
),

observation_vitals AS (
  -- 2. Full physiological snapshot (0-48h)
  SELECT 
    v.stay_id,
    AVG(v.heart_rate) AS heart_rate,
    AVG(v.mbp) AS mean_arterial_pressure,
    AVG(v.sbp) AS systolic_bp,
    AVG(v.resp_rate) AS resp_rate,
    AVG(v.spo2) AS spo2,
    AVG(v.temperature) AS temperature
  FROM `physionet-data.mimiciv_3_1_derived.vitalsign` v
  JOIN cohort c ON v.stay_id = c.stay_id
  WHERE v.charttime BETWEEN c.admittime AND DATETIME_ADD(c.admittime, INTERVAL 48 HOUR)
  GROUP BY v.stay_id
),

observation_labs AS (
  -- 3. Metabolic & Blood Stress (0-48h)
  -- 50813: Lactate, 50912: Creatinine, 51222: Hemoglobin, 50882: Bicarbonate
  SELECT 
    le.hadm_id,
    AVG(CASE WHEN le.itemid = 50813 THEN le.valuenum END) AS lactate,
    AVG(CASE WHEN le.itemid = 50912 THEN le.valuenum END) AS creatinine,
    AVG(CASE WHEN le.itemid = 51222 THEN le.valuenum END) AS hemoglobin,
    AVG(CASE WHEN le.itemid = 50882 THEN le.valuenum END) AS bicarbonate
  FROM `physionet-data.mimiciv_3_1_hosp.labevents` le
  JOIN cohort c ON le.hadm_id = c.hadm_id
  WHERE le.charttime BETWEEN c.admittime AND DATETIME_ADD(c.admittime, INTERVAL 48 HOUR)
    AND le.itemid IN (50813, 50912, 51222, 50882)
  GROUP BY le.hadm_id
),

target_vaso AS (
  -- 4. Target: Vasopressor Initiation (48-72h)
  SELECT DISTINCT v.stay_id, 1 AS label_vaso
  FROM `physionet-data.mimiciv_3_1_derived.vasoactive_agent` v
  JOIN cohort c ON v.stay_id = c.stay_id
  WHERE v.starttime BETWEEN DATETIME_ADD(c.admittime, INTERVAL 48 HOUR) AND DATETIME_ADD(c.admittime, INTERVAL 72 HOUR)
),

target_vent AS (
  -- 5. Target: Ventilator Initiation (48-72h)
  SELECT DISTINCT v.stay_id, 1 AS label_vent
  FROM `physionet-data.mimiciv_3_1_derived.ventilation` v
  JOIN cohort c ON v.stay_id = c.stay_id
  WHERE v.starttime BETWEEN DATETIME_ADD(c.admittime, INTERVAL 48 HOUR) AND DATETIME_ADD(c.admittime, INTERVAL 72 HOUR)
)

-- 6. Final Join
SELECT 
  c.stay_id, c.gender, c.age,
  ov.heart_rate, ov.mean_arterial_pressure, ov.systolic_bp, ov.resp_rate, ov.spo2, ov.temperature,
  ol.lactate, ol.creatinine, ol.hemoglobin, ol.bicarbonate,
  COALESCE(tvaso.label_vaso, 0) AS y_vaso,
  COALESCE(tvent.label_vent, 0) AS y_vent
FROM cohort c
JOIN observation_vitals ov ON c.stay_id = ov.stay_id
LEFT JOIN observation_labs ol ON c.hadm_id = ol.hadm_id
LEFT JOIN target_vaso tvaso ON c.stay_id = tvaso.stay_id
LEFT JOIN target_vent tvent ON c.stay_id = tvent.stay_id
