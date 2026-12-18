# TMDb 멀티모달 영화 장르 분류

> - **문제**: TMDb 영화 포스터(이미지)와 줄거리(텍스트)로 10개 장르 중 하나를 분류
> - **비교**: 이미지 인코더(직접 쌓은 CNN, ImageNet 사전학습 ResNet50) × 융합 방식(early, late, joint) 6개 조합에 이미지 단독 2개, 텍스트 단독 1개를 더한 9개 실험
> - **대표 결과**: ResNet + Transformer late fusion이 테스트 정확도 0.7287, F1(weighted) 0.7274로 가장 높았고, 텍스트 단독은 0.6893, 이미지 단독(ResNet)은 0.4885 (`results_single10_full/summary_report.txt`)

영화 포스터 이미지와 줄거리 요약 텍스트를 함께 사용해 10개 장르를 분류하는 실험 코드입니다. 단일 장르 데이터(`single10`)를 장르별로 균형을 맞춘 `single10_balanced`로 만든 뒤, 실험을 두 단계로 나눠 실행합니다.

- 1차: `CNN + early / late / joint + image_only + text_only`
- 2차: `RES + early / late / joint + image_only`

## 최종 실험 구성

- 원본 데이터: `./data`
- 단일장르 variant: `./data_variants/single10`
- 균형 variant: `./data_variants/single10_balanced`
- 1차 설정 파일: `experiments_single10_final_phase1_cnn.json`
- 2차 설정 파일: `experiments_single10_final_phase2_res.json`
- 최종 결과: `results_single10_full/summary_report.txt` (9개 실험 통합 순위)

전체 9개 실험을 두 단계로 나눠 실행합니다.

- 1차: 5개 실험
- 2차: 4개 실험

## 실행

```bash
pip install -r requirements.txt
export TMDB_API_KEY=<your_key>
python3 download_mmimdb.py --data_dir ./data --api_key $TMDB_API_KEY --per_genre_overrides_file ./collection_targets_single10_boosted.json && \
python3 prepare_dataset_variant.py --source_dir ./data --out_dir ./data_variants/single10 --single_genre_only --force && \
python3 prepare_dataset_variant.py --source_dir ./data_variants/single10 --out_dir ./data_variants/single10_balanced --balance_to_min --force && \
python3 preprocess.py ./data_variants/single10_balanced --max_text_len 96 && \
python3 launcher.py --config experiments_single10_final_phase1_cnn.json && \
python3 launcher.py --config experiments_single10_final_phase2_res.json
```

실행하면 결과가 단계별로 아래 파일에 저장됩니다.

- `results_single10_final_phase1_cnn/summary_report.txt`
- `results_single10_final_phase2_res/summary_report.txt`

## 기본 설정

| 항목 | 기본값 | 설명 |
|---|---|---|
| `gpus` | `[0, 1]` | 2 GPU 동시 사용 |
| `max_per_gpu` | `1` | GPU당 1실험만 실행 |
| `n_classes` | `10` | 기본 장르 수 |
| `batch_size` | `32` | 전체 배치 크기 |
| `epochs` | `50` | 학습 에폭 수 |
| `txt_lr` | `2e-5` | Transformer 텍스트 인코더 학습률 |
| `img_lr` | `5e-4` | 이미지 인코더 학습률 |
| `fusion_lr` | `1e-3` | 퓨전 및 분류기 학습률 |
| `freeze_bert` | `false` | 최종 실험은 텍스트 인코더도 함께 학습(fine-tuning) |

## 파일 구조

```text
├── launcher.py
├── experiments_single10_final_phase1_cnn.json
├── experiments_single10_final_phase2_res.json
├── multimodal_experiment.py
├── preprocess.py
├── download_mmimdb.py
├── prepare_dataset_variant.py
├── run_all.sh
└── requirements.txt
```

## 빠른 확인

```bash
python3 launcher.py --config experiments_single10_final_phase1_cnn.json --dry_run
python3 launcher.py --config experiments_single10_final_phase2_res.json --dry_run
```

## 발표 자료 가이드

- CNN 기준 퓨전별 도식화 가이드: `PPT_CNN_FUSION_DIAGRAM_GUIDE.md`

## 기본 10개 장르

- `Action`
- `Animation`
- `Comedy`
- `Crime`
- `Documentary`
- `Family`
- `Horror`
- `Music`
- `Romance`
- `Science Fiction`
