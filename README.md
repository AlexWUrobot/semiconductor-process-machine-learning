# Semiconductor process simulation and machine learning

[![tests](https://github.com/AlexWUrobot/semiconductor-process-machine-learning/actions/workflows/tests.yml/badge.svg)](https://github.com/AlexWUrobot/semiconductor-process-machine-learning/actions/workflows/tests.yml)

[English](#english) | [中文說明](#中文說明)

![Process flow diagram](docs/process_flow.png)

<a name="english"></a>

Making a chip takes very different kinds of physics, so each step needs a different kind of code. This repo
has one short simulator per step, with a demo that renders a GIF. Three [machine-learning demos](#machine-learning)
then use the simulators as data sources. Everything is Python (numpy, scipy, scikit-learn, matplotlib) and runs on
a laptop CPU.

It is a teaching project. The models are standard textbook ones, simplified where noted
[below](#what-is-simplified), and are not calibrated to any real fab.

## Building a transistor

All the steps chained together, building one NMOS transistor in cross-section. The shapes are illustrative and
not to scale.

![Full process flow](docs/gifs/00_full_flow.gif)

## Quick start

```bash
git clone https://github.com/AlexWUrobot/semiconductor-process-machine-learning.git
cd semiconductor-process-machine-learning
pip install -r requirements.txt

python demos/04_etching.py     # one demo; writes docs/gifs/04_etching.gif
python run_all.py              # every demo, in parallel
python -m pytest -q tests      # check the physics
```

Each simulator can also be used directly:

```python
from fabsim import oxidation, implant, wafer_test

oxidation.oxide_thickness(hours=1, temp_c=1000, ambient="wet")     # 0.388 um
implant.implant("B", energy_kev=100)["z"].mean()                   # about 300 nm
wafer_test.negative_binomial_yield(area_cm2=1.0, d0=0.1)           # 0.907
```

## The ten steps

| # | Step | Code | Method | Checked against |
|---|---|---|---|---|
| 1 | Crystal growth | [crystal.py](fabsim/crystal.py) | ODE for the melt mass balance | Scheil equation, dopant conservation |
| 2 | Oxidation | [oxidation.py](fabsim/oxidation.py) | Deal-Grove law | direct integration of the ODE |
| 3 | Lithography | [lithography.py](fabsim/lithography.py) | Fourier optics, Abbe source integration | diffraction limit of a grating |
| 4 | Etching | [etch.py](fabsim/etch.py) | 2D level set | known etch rates and undercut |
| 5 | Ion implantation | [implant.py](fabsim/implant.py) | Monte Carlo binary collisions | scattering integral, textbook ranges |
| 6 | Annealing | [diffusion.py](fabsim/diffusion.py) | implicit nonlinear diffusion PDE | Gaussian broadening, dose conservation |
| 7 | Deposition | [deposition.py](fabsim/deposition.py) | ray casting + level set | film thickness, step coverage, pinch-off |
| 8 | CMP | [cmp.py](fabsim/cmp.py) | Preston's law + pattern density | closed-form solution |
| 9 | Wafer test | [wafer_test.py](fabsim/wafer_test.py) | Monte Carlo defects | negative-binomial yield |
| 10 | Packaging | [packaging.py](fabsim/packaging.py) | sparse implicit heat equation | series thermal resistance |

### 1. Crystal growth
A crystal is pulled from molten silicon. Dopants prefer to stay in the liquid, so the melt gets richer and the
tail of the ingot ends up more heavily doped than the seed end.

![Crystal growth](docs/gifs/01_crystal_growth.gif)

### 2. Thermal oxidation
Hot silicon reacts with oxygen or steam to form SiO₂. Steam is several times faster, so it suits thick
isolation layers; dry oxygen gives thin, high-quality gate oxide. About 44% of the oxide thickness comes from
consumed silicon.

![Oxidation](docs/gifs/02_oxidation.gif)

### 3. Lithography
Light prints the mask pattern into resist. The lens blocks fine detail, so as the line width shrinks, corners
round, lines shorten, and finally the image disappears. With this simple illumination, dense lines are lost at
k₁ ≈ 0.29, before the theoretical limit of 0.25.

![Lithography](docs/gifs/03_lithography.gif)

### 4. Etching
Wet etching removes silicon in all directions and undercuts the mask. Reactive-ion etching is directional. The
Bosch process alternates etching and sidewall passivation to go deep, which leaves scalloped walls.

![Etching](docs/gifs/04_etching.gif)

### 5. Ion implantation
Dopant ions are fired into the wafer. At the same energy, light boron travels far deeper than heavy arsenic.

![Ion implantation](docs/gifs/05_ion_implantation.gif)

### 6. Annealing
Heat repairs the crystal and activates the dopants, but also makes them spread. A two-second spike at a higher
temperature moves the junction by about 1 nm; a 30-minute furnace anneal more than doubles its depth.

![Annealing](docs/gifs/06_annealing.gif)

### 7. Deposition
PVD travels in straight lines, so the trench mouth narrows while the inside stays nearly empty. CVD does better
but seals in a thin void. ALD coats every surface equally and fills the trench.

![Deposition](docs/gifs/07_deposition.gif)

### 8. Chemical-mechanical polishing
The wafer is polished flat. Sparse areas polish faster than dense ones, so the die ends up uneven. Adding
non-functional "dummy fill" shapes evens out the density and cuts the thickness range from about 300 nm to
125 nm in this example.

![CMP](docs/gifs/08_cmp.gif)

### 9. Wafer test and yield
Every die is probed. Larger dies are more likely to contain a defect, so they yield worse. Real defects
cluster, which makes yield better than purely random defects would predict.

![Wafer test](docs/gifs/09_wafer_test.gif)

### 10. Packaging
Good dies are packaged with a heat spreader. The demo pulses a hot spot on the die and follows the heat through
the thermal interface material (TIM) into the copper.

![Packaging](docs/gifs/10_packaging.gif)

## Machine learning

Three common uses of ML in a fab. All data is **simulated**, so the scores show how the methods compare here, not
how they would do on real wafers.

| # | Task | Code | Model | Result on simulated data |
|---|---|---|---|---|
| 11 | Name the defect pattern on a wafer | [wafer_maps.py](ml/wafer_maps.py) | random forest | 93% accuracy with rotation-invariant features, 77% on raw maps |
| 12 | Predict thickness without measuring | [virtual_metrology.py](ml/virtual_metrology.py) | physics + Gaussian process | 4.4 nm error, against 17.8 nm for physics alone |
| 13 | Find a good etch recipe in few trials | [recipe_optimization.py](ml/recipe_optimization.py) | Bayesian optimisation | beat random search in 9 of 12 runs |

### 11. Wafer-map classification
The pattern of failed dies hints at which tool misbehaved. The same classifier is trained twice: on the raw
pass/fail map, and on features that do not change when the wafer is rotated. The features reach 88% with 48
labelled wafers; the raw maps do not get there with 1,600. Scratches and small clusters are the hardest classes
(83-84%). Accuracy is measured on 1,500 held-out wafers.

![Wafer-map classification](docs/gifs/11_ml_wafer_maps.gif)

### 12. Virtual metrology
A steam furnace runs 400 wafers, and only one in ten is measured. The thermocouple slowly drifts, so the
Deal-Grove model gradually goes wrong. A Gaussian process learns the *error* of the physics model from the few
measured wafers. Each prediction uses only earlier measurements.

| Method | Mean RMSE over 5 runs | Range |
|---|---|---|
| Physics + ML | **4.4 nm** | 3.5 to 5.3 |
| Machine learning only | 10.1 nm | 6.3 to 21.4 |
| Reuse the last wafer of the same recipe | 11.1 nm | 9.8 to 12.6 |
| Physics only | 17.8 nm | 17.7 to 18.1 |

ML alone is barely better than reusing the last measurement: it has too few wafers to learn the physics.

![Virtual metrology](docs/gifs/12_ml_virtual_metrology.gif)

### 13. Recipe optimisation
Every etch trial costs a wafer. Bayesian optimisation models the results so far and picks the most promising
recipe to try next. The score combines depth error, undercut, mask loss and tool time. After 30 wafers the median
score is 2.6, against 3.6 for random search. It does not win every time: random search was as good or better in 3
of the 12 runs.

![Recipe optimisation](docs/gifs/13_ml_recipe_optimization.gif)

## What is simplified

- **Oxidation:** the fast initial growth of dry oxide is approximated by a 25 nm starting thickness, so the
  model is not valid for modern ultra-thin gate oxides.
- **Lithography:** scalar optics and a fixed resist threshold; no polarisation, 3D-mask effects or EUV.
- **Etching and deposition:** 2D, with relative rates chosen for illustration.
- **Implantation:** amorphous silicon, so no channelling. Boron's electronic stopping is scaled by an empirical
  1.59. Mean depths at 100 keV are within 25% of approximate textbook values (B 300, P 124, As 58 nm).
- **Annealing:** no transient-enhanced diffusion or dopant clustering, so real junctions are deeper.
- **CMP, yield and packaging:** the die layout, defect density and power levels are made-up examples.
- **Machine learning:** defect patterns, sensor noise, sensor drift and the link between etch knobs and etch rates
  are invented. Real data is messier: mixed patterns, unbalanced classes and wrong labels.

---

<a name="中文說明"></a>

## 中文說明

製造晶片的每一道製程，背後的物理都不同，所以需要的程式也不同。這個專案為每一道製程各寫了一個簡短的模擬器，
並附上會輸出 GIF 的示範程式。另有三個機器學習示範，
以這些模擬器產生資料。全部使用 Python（numpy、scipy、scikit-learn、matplotlib），一般筆電的 CPU 就能執行。

這是教學用專案，採用教科書中的標準模型並加以簡化，沒有針對任何實際晶圓廠校正。

| # | 製程 | 程式 | 計算方法 | 示範重點 |
|---|---|---|---|---|
| 1 | 長晶 | [crystal.py](fabsim/crystal.py) | 熔湯質量守恆 ODE | 摻雜往晶棒尾端累積 |
| 2 | 氧化 | [oxidation.py](fabsim/oxidation.py) | Deal-Grove 模型 | 濕氧比乾氧快數倍 |
| 3 | 微影 | [lithography.py](fabsim/lithography.py) | 傅立葉光學（Abbe 成像） | 線寬太小時影像消失 |
| 4 | 蝕刻 | [etch.py](fabsim/etch.py) | 二維 level set | 濕蝕刻、RIE 與 Bosch 的輪廓差異 |
| 5 | 離子佈植 | [implant.py](fabsim/implant.py) | 蒙地卡羅二體碰撞 | 相同能量下，硼比砷深得多 |
| 6 | 退火 | [diffusion.py](fabsim/diffusion.py) | 隱式非線性擴散方程 | 尖峰退火可維持淺接面 |
| 7 | 薄膜沉積 | [deposition.py](fabsim/deposition.py) | 光線投射 + level set | PVD 開口變窄、CVD 留下孔洞、ALD 填滿 |
| 8 | 化學機械研磨 | [cmp.py](fabsim/cmp.py) | Preston 定律 + 圖案密度 | dummy fill 改善厚度均勻性 |
| 9 | 晶圓測試 | [wafer_test.py](fabsim/wafer_test.py) | 蒙地卡羅缺陷模擬 | 晶粒越大，良率越低 |
| 10 | 封裝 | [packaging.py](fabsim/packaging.py) | 稀疏矩陣隱式熱傳方程 | 熱點如何經由銅散熱片擴散 |

### 機器學習

所有資料皆為**模擬資料**，分數只用來比較方法，不代表在真實晶圓上的表現。

| # | 任務 | 程式 | 模型 | 模擬資料上的結果 |
|---|---|---|---|---|
| 11 | 晶圓圖缺陷分類 | [wafer_maps.py](ml/wafer_maps.py) | 隨機森林 | 旋轉不變特徵 93%，原始晶圓圖 77% |
| 12 | 虛擬量測 | [virtual_metrology.py](ml/virtual_metrology.py) | 物理模型 + 高斯過程 | 誤差 4.4 nm，僅用物理模型為 17.8 nm |
| 13 | 蝕刻配方最佳化 | [recipe_optimization.py](ml/recipe_optimization.py) | 貝氏最佳化 | 12 次中有 9 次優於隨機搜尋 |

```bash
pip install -r requirements.txt
python demos/04_etching.py     # 執行單一示範
python run_all.py              # 平行執行全部示範，重新產生所有 GIF
python -m pytest -q tests      # 驗證物理模型
```

製程動畫請見[英文說明](#the-ten-steps)，機器學習動畫請見 [Machine learning](#machine-learning)，模型的簡化假設列於 [What is simplified](#what-is-simplified)。

## License

[MIT](LICENSE)
