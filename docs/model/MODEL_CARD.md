# Model Card

## Thong tin chung

- Ten: Motorcycle Helmet Detection Model
- Kien truc: YOLOv8n
- Tep trong ung dung: `models/best.pt`
- So lop: 3
- Kich thuoc suy luan: 640 x 640

## Nhan

| ID | Ten | Y nghia |
|---:|---|---|
| 0 | `BikeWithRider` | Xe may va nguoi lai |
| 1 | `NoHelmet` | Nguoi lai khong doi mu |
| 2 | `Helmet` | Nguoi lai co doi mu |

## Du lieu va huan luyen

Model duoc fine-tune tu YOLOv8n pretrained tren EdgeVision Motorcycle Helmet Detection Dataset. Du lieu duoc chia thanh train, validation va test; tap test la tap holdout khong dung trong qua trinh huan luyen.

Thong so chinh:

- Input: 640 x 640.
- Batch size: 16.
- Early stopping patience: 10.
- Random seed: 42.
- Co the chay tren CPU; GPU CUDA duoc ho tro neu cai dung PyTorch GPU.

## Ket qua

So lieu validation:

- Precision: 0.8761.
- Recall: 0.7891.
- mAP50: 0.8546.
- mAP50-95: 0.5928.

So lieu test holdout:

- Precision: 0.658.
- Recall: 0.621.
- mAP50: 0.638.
- mAP50-95: 0.372.

Hai nhom so lieu tren dung hai tap du lieu khac nhau va khong duoc tron trong cung mot bang danh gia.

## Han che

Model co the giam do chinh xac khi doi tuong qua nho, bi che khuất, anh sang yeu, goc quay nghieng hoac co nhieu nguoi tren cung mot xe.

Model chi phuc vu hoc tap va demo. Khong su dung ket qua don le de dua ra quyet dinh xu phat ngoai thuc te.
