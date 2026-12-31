# Calculation Verification / 計算の検証

This page helps you decide whether to trust a level or an amplitude from wandas.
It covers four results: calibration, A-weighting, LAeq, and FFT amplitude. Each
table shows the expected value, the value wandas gives, the difference, and the
difference that is allowed.

wandas の出すレベルや振幅を信じてよいかを、読んで判断するためのページです。校正、
A 特性、LAeq、FFT の振幅の 4 つを扱います。どの表にも、期待値、wandas の値、差、
許容差があります。

The tables are computed when this site is built, from the current `main` branch.
If a value leaves its tolerance, CI and the site build fail.

表は、このサイトを組み立てるたびに、`main` ブランチの wandas で計算します。値が許容差を
外れると、CI とサイトの組み立てが失敗します。

## Kinds of evidence / 証拠の種類

Each table is labeled with one kind. They do not prove the same thing.

表には、次のどれか 1 つを付けています。示せることは、それぞれ違います。

| Kind / 種類 | What it shows / 示せること |
| --- | --- |
| Closed-form value / 理論値 | The result equals a formula that is worked out in the script, not in wandas. / wandas ではなくスクリプトの中で計算した式と一致する |
| Independent implementation / 独立した実装 | Separately written code gives the same result. Both could still share a wrong assumption. / 別に書かれたコードと一致する。ただし、両方が同じ思い違いをしている可能性は残る |
| Tolerance from a standard / 規格の許容差 | The result is within published limits. The limits can be wide, so this is the weakest check of accuracy. / 公表された限度の中にある。限度が広いことがあり、正確さの確認としては最も弱い |

wandas calls NumPy and SciPy, so agreement with the same NumPy or SciPy routine is
not counted as evidence here.

wandas は NumPy と SciPy を呼んでいるので、同じ関数との一致は、ここでは証拠に数えません。

```python exec="on" session="verification"
import importlib.util
import sys
from pathlib import Path

import wandas

script = Path(wandas.__file__).resolve().parents[1] / "scripts" / "calculation_verification.py"
spec = importlib.util.spec_from_file_location("calculation_verification", script)
verification = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = verification
spec.loader.exec_module(verification)
```

## Calibration / 校正

`ChannelCalibration` multiplies raw samples by a factor and sets the reference for
dB. An FFT level uses the peak amplitude, so a sine reads 3.01 dB higher there than
in `leq()`.

`ChannelCalibration` は、生のサンプルに係数をかけ、dB の基準値を決めます。FFT のレベルは
振幅のピーク値から求めるので、正弦波では `leq()` より 3.01 dB 大きくなります。

```python exec="on" session="verification"
print(verification.render("calibration"))
```

## A-weighting / A 特性

```python exec="on" session="verification"
print(verification.render("a-weighting"))
```

### An error that was found and fixed / 見つけて直した誤り

Up to 0.11, the time-domain A, B and C filters attenuated too much near the top of
the frequency range. At 48 kHz, an A-weighted 20 kHz tone read more than 15 dB low, and
A-weighted white noise read 0.87 dB low. The filter was a bilinear transform of the
analog filter without correction for its frequency warping. A cross-check against
another implementation found it.
[#617](https://github.com/kasahart/wandas/pull/617) replaced the design in 0.12.0.

0.11 までは、時間波形にかける A・B・C 特性のフィルタが、高い周波数で音を弱めすぎていました。
48 kHz の録音では、A 特性をかけた 20 kHz の音が 15 dB 以上、白色雑音が 0.87 dB 小さく
出ていました。原因は、アナログフィルタを双一次変換したときに、周波数のずれを補正して
いなかったことです。別の実装と照らし合わせて見つけ、0.12.0 の
[#617](https://github.com/kasahart/wandas/pull/617) で設計を変えました。

```python exec="on" session="verification"
print(verification.render_weighting_history())
```

The "before" values come from the old filter, which wandas keeps to replay Recipes
written with the older versions. / 「修正前」は、古い版の Recipe をやり直すために
残してある、以前のフィルタの値です。

Two things hid the error. The tests checked the filter at sampling rates of 270 kHz
and above, where the warping is small. And the wrong values at 48 kHz were still
inside the class 1 limits above, which have no lower limit at 20 kHz.

見逃した理由は 2 つあります。試験では、ずれが小さくなる 270 kHz 以上のサンプリング周波数で
フィルタを調べていました。また、48 kHz での誤った値も、上の表のクラス 1 の限度には
入っていました。20 kHz には下の限度がないためです。

These checks guard it now / 今は、次の試験で見張っています:

- [`test_weighting.py`](https://github.com/kasahart/wandas/blob/main/tests/processing/test_weighting.py)
  compares the A, B and C filters with the analog curves at eight sampling rates
  from 8 kHz to 192 kHz. / 8 kHz から 192 kHz までの 8 つのサンプリング周波数で、A・B・C 特性を
  アナログの曲線と比べます。
- [`test_calculation_verification.py`](https://github.com/kasahart/wandas/blob/main/tests/docs/test_calculation_verification.py)
  checks every row on this page, and confirms that the old filter would fail. /
  このページのすべての行を確かめ、以前のフィルタなら失敗することも確かめます。

## LAeq

`leq("A")` applies the A-weighting filter above and averages the energy over the
whole recording.

`leq("A")` は、上の A 特性フィルタをかけ、録音全体のエネルギーを平均します。

```python exec="on" session="verification"
print(verification.render("laeq"))
```

## FFT amplitude / FFT の振幅

`fft()` gives the peak amplitude of each frequency component in the input unit. See
[Spectral Numerical Contracts](spectral-numerical-contracts.md) for the definition.

`fft()` は、各周波数成分の振幅（ピーク値）を入力の単位で返します。定義は
[Spectral Numerical Contracts](spectral-numerical-contracts.md) にあります。

```python exec="on" session="verification"
print(verification.render("fft"))
```

## Versions / 使った版

```python exec="on" session="verification"
print(verification.render_versions())
```

`main` can hold changes made after the wandas version shown here. / `main` には、ここに
出ている wandas の版より後の変更が入っていることがあります。

To compute the tables yourself, clone the repository and run this with Python 3.12 or
later. / 自分で計算するには、リポジトリを取得し、Python 3.12 以上で次を実行します。

```bash
uv run --python 3.12 --group docs python scripts/calculation_verification.py
```

## What this page does not claim / このページが示さないこと

- It is not a certificate of conformity to IEC 61672-1 or any other standard. A
  standard covers the whole instrument, including the microphone. / IEC 61672-1 などの規格への
  適合証明ではありません。規格は、マイクロホンを含む測定器全体を対象にしています。
- The class 1 limits come from phonometry's published copy of the table in IEC 61672-1:2013.
  They were not checked against the standard itself. / クラス 1 の限度は、phonometry が公開している
  IEC 61672-1:2013 の表の写しによります。規格の原本とは照合していません。
- A correct calculation cannot fix a wrong calibration factor or a poor recording. /
  計算が正しくても、校正係数の誤りや録音の問題は直せません。
- The A-weighting filter has no stated accuracy above 0.9 × Nyquist. / ナイキスト周波数の
  0.9 倍より上では、A 特性フィルタの正確さを示していません。
- Functions not listed here are not covered, including time weighting (`sound_level()`),
  octave bands and loudness. / 時間重み付け（`sound_level()`）、オクターブバンド、ラウドネスなど、
  ここにない計算は対象外です。
