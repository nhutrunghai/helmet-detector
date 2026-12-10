# Video CCTV Giao Thong Xe May

These are short, fixed-camera traffic clips selected to keep motorcycles as the
main objects of interest. Some clips still contain occasional cars, as the
source recordings show real mixed traffic. They are for demonstrating video
input, detection, and tracking in this project.

## Source and license

- Dataset: Motorcycle Crime Gangs in CCTV Video Footage
- Authors: Versa Syahputra Santo, Gamma Kosala, and Rifki Wijaya
- DOI: 10.17632/d6x6hw8gyh.1
- Source: https://data.mendeley.com/datasets/d6x6hw8gyh/1
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)

The selected clips come from the dataset's `Normal` group: ordinary traffic
recorded by fixed public CCTV cameras in Indonesia. They have no helmet
compliance labels, so they must not be used to measure the helmet model's
accuracy or as labeled training data.

## Included clips

| File | Original file | Video | Scene |
| --- | --- | --- | --- |
| `cctv_xe_may_thua_01.mp4` | `normal-1.000.mp4` | 704x576, 30 FPS, 6.0 s | Daylight, fixed roadside camera, sparse motorcycles |
| `cctv_xe_may_thua_02.mp4` | `normal-9.006.mp4` | 640x480, 30 FPS, 5.1 s | Daylight, fixed intersection camera, sparse motorcycles |
| `cctv_xe_may_vua_01.mp4` | `normal-1.004.mp4` | 704x576, 30 FPS, 6.0 s | Daylight, fixed roadside camera, moderate motorcycles with occasional other vehicles |

The original videos include normal CCTV overlays such as timestamp, camera
name, or agency watermark. No detection boxes were added to these files. The
footage is SD CCTV quality, so small or distant helmets may not be visible
enough for reliable evaluation.
