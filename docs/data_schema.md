# Data Schema

This project supports two data modes: synthetic demo data and real-data candidate ingestion.

## Demo AIS

Required fields:

```text
sample_id,mmsi,timestamp,lon,lat,ais_x,ais_y,speed,course,heading,environment
```

`ais_x` and `ais_y` are local projected coordinates. If real inputs only contain longitude and latitude, convert them to a local projected system before strict supervised training.

## Demo Detections

Required fields:

```text
sample_id,image_path,timestamp,cx,cy,w,h,theta
```

Recommended optional fields:

```text
raw_image_x,raw_image_y,confidence,environment
```

## Demo Labels

Required fields:

```text
sample_id,true_dx,true_dy,corrected_x,corrected_y
```

`true_dx` and `true_dy` are the supervised correction targets.

## Calibration-Only Tables

Some real calibration tables only contain:

```text
MMSI,Lon,Lat,a,b,c,d
```

Those fields are useful for candidate alignment and visualization, but they are not enough for strict supervised training because they lack image identity, timestamps, or explicit correction targets.

## Strict Versus Candidate Mode

Strict supervised training requires AIS, detections, and labels to share `sample_id` or `image_id`, and labels must contain correction targets. Candidate mode can use MMSI, spatial distance, and a time window to propose alignment pairs.
