# Native HDR validation of zensim-b

Measured November 28–29, 2026. The comparison covers **996/996 HDR image pairs** across four public HDR corpora. The primary statistic is pooled Spearman ρ for AIC-HDR2025, UPIQ-380 and each Rousselot panel. SI-HDR uses mean within-block Spearman ρ.

| Panel | zensim-a | zensim-b | B − A | Leading HDR-native peer | Peer ρ |
| --- | --- | --- | --- | --- | --- |
| AIC-HDR2025 · PQ capped at 1,000 nits | 0.845 | 0.869 | +0.025 | HDR-VDP-2 | 0.946 |
| UPIQ-380 | 0.811 | 0.847 | +0.036 | HDR-VDP-2.2 (riqa) | 0.893 |
| Rousselot HDdtb · BT.2020 | 0.880 | 0.865 | -0.014 | CVVDP HDR (BT.2020, panel ppd) | 0.856 |
| Rousselot 4Kdtb · BT.2020 | 0.866 | 0.869 | +0.003 | PU21-PSNR | 0.855 |
| SI-HDR · within block | 0.642 | 0.625 | -0.017 | PU21-PSNR | 0.725 |

B improves pooled rank correlation on AIC-HDR2025 and UPIQ-380. The UPIQ within-source mean remains 0.963 for both profiles. A leads on HDdtb, while the profiles are close on 4Kdtb. SI-HDR favors simpler luminance and error measures for ranking reconstructions within the same exposure block. Display-nits RMSE leads at 0.739.

## Method and model provenance

- zensim-a is Profile A with the 24,504-byte rev7_mix_h128_2026-11-03.bin bake. SHA-256 d5e2a56db35c32620d9f9d9c19ba3bc78bd8fea2b8cd933cde8447428d85e62a.
- zensim-b is Profile B with the 8,293-byte zensim_b_d1_2026-11-28.bin bake. SHA-256 f3af0b7bc11a8e10773a32ff8de553ea8495398f94ef4c50ca4b2acde8369af6.
- Both weight hashes match across zensimx a360fcdb62d9b9ec17a715b6f50b383f0f244bac and zensim 27fcf921438a560910b6c2e4a0c4bad0cfc7e36c. Both scorers used the 203 cd/m² reference-white cube-root XYB ingress. RefMoments2 used Profile B's directed features with each fitted JND head. Moments2 used symmetric features with separate fitted JND heads. Locally evaluated heads and HDR-VDP/CVVDP peers used riqa a1c58abaa05a9f5a42f350e738fdebfd42224df5. CHdr is the existing experimental PU-linear HDR control.
- A and B used their frozen SDR-trained bakes. The two mix60 heads used **5% AIC-HDR in their training recipe**. The asterisks mark their AIC-HDR2025 rows. The four Moments2 and RefMoments2 heads were applied zero-shot on UPIQ-380, Rousselot and SI-HDR. These HDR panels have prior research exposure and are report-only in this comparison.
- Metrics were oriented to agree with the human target. Point estimates use the full panel. Pooled SROCC CIs resample source clusters 2,000 times. PLCC uses a four-parameter monotone logistic fitted on the evaluated panel and describes association after remapping. Kendall uses τ-b. Within-source ρ is the unweighted average across sources. SI-HDR uses a source-and-exposure block and keeps the two blocks together when resampling a scene.
- HDR-VDC and AVT-VQDB-UHD-1-HDR are excluded. The retained score and feature artifacts lack the decoded pixels required to evaluate these bakes.

### Reference white

| Panel | 100 cd/m² | 203 cd/m² | 255 cd/m² |
| --- | --- | --- | --- |
| AIC-HDR2025 at 1,000-nit cap | 0.876 | 0.869 | 0.867 |
| UPIQ-380 | 0.847 | 0.847 | 0.847 |

The 100 and 255 cd/m² rows are diagnostic front-end substitutions with the frozen B bake. AIC-HDR2025's 1,000 vs 10,000 cd/m² settings change only the PQ decode cap. The A parity joins matched 100/100 rows at each cap against the November 14 TSV, with maximum absolute difference **0.0 score points** at its recorded precision.

## AIC-HDR2025 · 100 pairs, 5 sources

JND is lower for higher quality. Source images are 16-bit PQ BT.2020. The published CSV supplies the HDR-native, PQ-domain and tone-mapped peers. The four codec columns each have 25 pairs. An asterisk marks 5% AIC-HDR in-recipe. [AIC-HDR2025 dataset](https://github.com/jpeg-aic/AIC-HDR2025)

| Metric | SROCC | 95% CI | PLCC | Kendall τ-b | Within-source ρ | AVIF | JPEG-AI | JPEG-XL | JPEG-XT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HDR-VDP-2 | 0.946 | [0.935, 0.958] | 0.936 | 0.793 | 0.949 | 0.949 | 0.973 | 0.972 | 0.965 |
| Moments2-mix60-fit (PQ 10000 nit)* | 0.898 | [0.858, 0.955] | 0.894 | 0.713 | 0.946 | 0.868 | 0.922 | 0.940 | 0.921 |
| RefMoments2-mix60-fit (PQ 1000 nit)* | 0.896 | [0.856, 0.951] | 0.889 | 0.707 | 0.940 | 0.884 | 0.909 | 0.941 | 0.934 |
| SSIMULACRA 2 | 0.895 | [0.855, 0.968] | 0.906 | 0.711 | 0.958 | 0.871 | 0.855 | 0.895 | 0.928 |
| RefMoments2-mix60-fit (PQ 10000 nit)* | 0.895 | [0.865, 0.956] | 0.897 | 0.706 | 0.943 | 0.882 | 0.905 | 0.948 | 0.914 |
| Moments2-mix60-fit (PQ 1000 nit)* | 0.892 | [0.850, 0.949] | 0.888 | 0.701 | 0.941 | 0.859 | 0.917 | 0.943 | 0.935 |
| Butteraugli-pnorm | 0.886 | [0.838, 0.955] | 0.883 | 0.694 | 0.947 | 0.881 | 0.882 | 0.918 | 0.924 |
| zensim-b (PQ 1000 nit, 100w) | 0.876 | [0.831, 0.939] | 0.873 | 0.681 | 0.940 | 0.866 | 0.906 | 0.931 | 0.909 |
| zensim-b (PQ 10000 nit, 203w) | 0.874 | [0.825, 0.941] | 0.874 | 0.677 | 0.946 | 0.845 | 0.888 | 0.927 | 0.922 |
| zensim-b (PQ 1000 nit, 203w) | 0.869 | [0.824, 0.936] | 0.868 | 0.672 | 0.937 | 0.842 | 0.902 | 0.931 | 0.908 |
| RefMoments2-fit (PQ 10000 nit) | 0.869 | [0.820, 0.947] | 0.868 | 0.669 | 0.931 | 0.861 | 0.907 | 0.934 | 0.860 |
| zensim-b (PQ 1000 nit, 255w) | 0.867 | [0.821, 0.934] | 0.865 | 0.669 | 0.937 | 0.842 | 0.900 | 0.931 | 0.901 |
| RefMoments2-fit (PQ 1000 nit) | 0.861 | [0.794, 0.946] | 0.857 | 0.660 | 0.920 | 0.846 | 0.895 | 0.935 | 0.869 |
| zensim-a (PQ 10000 nit, 203w) | 0.849 | [0.791, 0.931] | 0.863 | 0.650 | 0.930 | 0.856 | 0.845 | 0.902 | 0.924 |
| Moments2-fit (PQ 1000 nit) | 0.846 | [0.765, 0.940] | 0.837 | 0.643 | 0.907 | 0.833 | 0.900 | 0.947 | 0.877 |
| Moments2-fit (PQ 10000 nit) | 0.846 | [0.781, 0.934] | 0.848 | 0.641 | 0.905 | 0.831 | 0.899 | 0.951 | 0.855 |
| Butteraugli-max | 0.845 | [0.813, 0.898] | 0.836 | 0.641 | 0.881 | 0.955 | 0.866 | 0.965 | 0.768 |
| zensim-a (PQ 1000 nit, 203w) | 0.845 | [0.787, 0.926] | 0.858 | 0.645 | 0.918 | 0.852 | 0.846 | 0.903 | 0.913 |
| PU2-IW-PSNR | 0.828 | [0.746, 0.907] | 0.813 | 0.623 | 0.873 | 0.903 | 0.926 | 0.938 | 0.865 |
| IW-PSNR after TM | 0.817 | [0.723, 0.936] | 0.804 | 0.614 | 0.914 | 0.854 | 0.812 | 0.913 | 0.858 |
| PU2-IW-SSIM | 0.768 | [0.676, 0.886] | 0.757 | 0.566 | 0.837 | 0.845 | 0.887 | 0.912 | 0.884 |
| CVVDP | 0.753 | [0.633, 0.917] | 0.736 | 0.557 | 0.900 | 0.705 | 0.766 | 0.840 | 0.827 |
| zensim-c-hdr (PU 1000 nit) | 0.751 | [0.674, 0.870] | 0.748 | 0.545 | 0.841 | 0.827 | 0.853 | 0.928 | 0.841 |
| zensim-c-hdr (PU 10000 nit) | 0.751 | [0.677, 0.870] | 0.747 | 0.543 | 0.846 | 0.825 | 0.853 | 0.928 | 0.841 |
| PSNR-HVS after TM | 0.748 | [0.649, 0.891] | 0.730 | 0.546 | 0.861 | 0.806 | 0.816 | 0.895 | 0.805 |
| HDR-VDP-3 (detect) | 0.744 | [0.609, 0.916] | 0.742 | 0.554 | 0.899 | 0.748 | 0.715 | 0.828 | 0.840 |
| PU2-MS-SSIM | 0.743 | [0.661, 0.893] | 0.770 | 0.555 | 0.909 | 0.786 | 0.702 | 0.831 | 0.714 |
| VMAF-neg after TM | 0.721 | [0.652, 0.904] | 0.713 | 0.526 | 0.837 | 0.789 | 0.784 | 0.805 | 0.854 |
| IW-SSIM after TM | 0.680 | [0.499, 0.907] | 0.676 | 0.492 | 0.892 | 0.675 | 0.588 | 0.792 | 0.760 |
| VMAF after TM | 0.680 | [0.605, 0.865] | 0.678 | 0.489 | 0.791 | 0.772 | 0.752 | 0.769 | 0.844 |
| PU2-SSIM | 0.676 | [0.609, 0.898] | 0.676 | 0.483 | 0.889 | 0.731 | 0.648 | 0.762 | 0.760 |
| IW-PSNR (PQ) | 0.670 | [0.579, 0.799] | 0.658 | 0.484 | 0.734 | 0.888 | 0.936 | 0.823 | 0.851 |
| SSIM after TM | 0.660 | [0.516, 0.877] | 0.636 | 0.475 | 0.875 | 0.632 | 0.682 | 0.828 | 0.703 |
| IW-SSIM (PQ) | 0.658 | [0.534, 0.821] | 0.647 | 0.471 | 0.780 | 0.782 | 0.727 | 0.892 | 0.824 |
| PU2-PSNR | 0.621 | [0.508, 0.851] | 0.622 | 0.438 | 0.792 | 0.712 | 0.661 | 0.781 | 0.782 |
| PSNR-Y after TM | 0.611 | [0.470, 0.858] | 0.612 | 0.436 | 0.816 | 0.689 | 0.625 | 0.738 | 0.752 |
| VMAF-neg (PQ) | 0.604 | [0.536, 0.762] | 0.599 | 0.437 | 0.718 | 0.814 | 0.823 | 0.837 | 0.788 |
| SSIM | 0.600 | [0.464, 0.791] | 0.585 | 0.422 | 0.741 | 0.704 | 0.748 | 0.918 | 0.710 |
| PSNR-Y (PQ) | 0.596 | [0.502, 0.776] | 0.586 | 0.424 | 0.733 | 0.768 | 0.742 | 0.826 | 0.830 |
| VMAF (PQ) | 0.585 | [0.520, 0.744] | 0.584 | 0.422 | 0.691 | 0.802 | 0.771 | 0.824 | 0.774 |
| MS-SSIM (PQ) | 0.549 | [0.408, 0.770] | 0.539 | 0.387 | 0.766 | 0.646 | 0.597 | 0.876 | 0.668 |
| MS-SSIM after TM | 0.538 | [0.366, 0.850] | 0.532 | 0.387 | 0.856 | 0.532 | 0.494 | 0.710 | 0.561 |
| PSNR-HVS (PQ) | 0.526 | [0.397, 0.721] | 0.520 | 0.370 | 0.639 | 0.818 | 0.873 | 0.889 | 0.614 |
| SSIMULACRA 1 | 0.512 | [0.394, 0.825] | 0.546 | 0.359 | 0.892 | 0.552 | 0.477 | 0.564 | 0.495 |
| LGFM | 0.421 | [0.185, 0.747] | 0.461 | 0.296 | 0.747 | 0.455 | 0.454 | 0.678 | 0.556 |

## UPIQ-380 · 380 pairs, 30 sources

Absolute-linear BT.709 EXR pairs from Narwaria (140) and Korshunov (240). JOD increases with quality. The stored UPIQ panel used its per-condition PPD for HDR-VDP and the default 75.4 PPD geometry for local CVVDP HDR. All 50/50 development IDs matched across four sources. The local versus published HDR-VDP-2.2 rank agreement was **0.950**. Each column compares with the same human JOD labels. Published scores retain their own evaluation settings. [UPIQ paper](https://arxiv.org/abs/2012.10758)

| Metric | SROCC | 95% CI | PLCC | Kendall τ-b | Within-source ρ | Narwaria ρ | Korshunov ρ | Dev50 ρ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HDR-VDP-2.2 (riqa) | 0.893 | [0.853, 0.930] | 0.887 | 0.707 | 0.958 | 0.882 | 0.945 | 0.913 |
| HDR-VQM | 0.877 | [0.818, 0.929] | 0.870 | 0.688 | 0.968 | 0.893 | 0.954 | 0.848 |
| PU-PieAPP (published) | 0.875 | [0.814, 0.923] | 0.875 | 0.689 | 0.922 | 0.778 | 0.925 | 0.829 |
| NLPD | 0.848 | [0.764, 0.922] | 0.851 | 0.660 | 0.969 | 0.827 | 0.954 | 0.953 |
| zensim-b (203w) | 0.847 | [0.779, 0.914] | 0.853 | 0.657 | 0.963 | 0.871 | 0.951 | 0.955 |
| zensim-b (255w) | 0.847 | [0.776, 0.914] | 0.853 | 0.656 | 0.963 | 0.863 | 0.951 | 0.960 |
| zensim-b (100w) | 0.847 | [0.786, 0.911] | 0.852 | 0.654 | 0.963 | 0.886 | 0.950 | 0.950 |
| HDR-VDP-3 (riqa Q_JOD) | 0.834 | [0.747, 0.917] | 0.833 | 0.648 | 0.971 | 0.817 | 0.954 | 0.933 |
| CVVDP HDR (riqa) | 0.830 | [0.720, 0.925] | 0.833 | 0.651 | 0.958 | 0.780 | 0.969 | 0.919 |
| HDR-VDP-2.2 (official) | 0.812 | [0.745, 0.880] | 0.801 | 0.609 | 0.957 | 0.886 | 0.948 | 0.824 |
| zensim-a (203w) | 0.811 | [0.723, 0.907] | 0.814 | 0.625 | 0.963 | 0.823 | 0.958 | 0.943 |
| Moments2-mix60-fit | 0.788 | [0.622, 0.918] | 0.790 | 0.622 | 0.958 | 0.660 | 0.957 | 0.958 |
| RefMoments2-mix60-fit | 0.780 | [0.621, 0.909] | 0.780 | 0.610 | 0.950 | 0.640 | 0.940 | 0.958 |
| PU21-SSIM | 0.740 | [0.620, 0.859] | 0.737 | 0.549 | 0.933 | 0.676 | 0.919 | 0.736 |
| PU21-FSIM | 0.718 | [0.623, 0.822] | 0.702 | 0.525 | 0.951 | 0.872 | 0.936 | 0.768 |
| Moments2-fit | 0.694 | [0.492, 0.885] | 0.729 | 0.550 | 0.931 | 0.464 | 0.947 | 0.950 |
| RefMoments2-fit | 0.694 | [0.501, 0.878] | 0.721 | 0.541 | 0.924 | 0.485 | 0.933 | 0.944 |
| BRISQUE | 0.689 | [0.606, 0.779] | 0.689 | 0.496 | 0.782 | 0.593 | 0.782 | 0.822 |
| PIQE | 0.668 | [0.568, 0.773] | 0.706 | 0.483 | 0.860 | 0.647 | 0.697 | 0.607 |
| zensim-c-hdr | 0.666 | [0.512, 0.821] | 0.671 | 0.490 | 0.934 | 0.643 | 0.928 | 0.808 |
| NIQE | 0.660 | [0.522, 0.780] | 0.705 | 0.481 | 0.817 | 0.487 | 0.768 | 0.712 |
| PU21-PSNR (riqa) | 0.563 | [0.367, 0.768] | 0.616 | 0.412 | 0.927 | 0.405 | 0.863 | 0.833 |
| PU21-PSNR (official) | 0.549 | [0.389, 0.744] | 0.604 | 0.398 | 0.923 | 0.571 | 0.879 | 0.718 |
| PSNR | 0.461 | [0.273, 0.665] | 0.494 | 0.329 | 0.877 | 0.194 | 0.720 | 0.698 |
| FSIM | 0.457 | [0.320, 0.614] | 0.501 | 0.320 | 0.741 | 0.528 | 0.645 | 0.291 |

## Rousselot-HDR · 192 pairs

The HDdtb and 4Kdtb panels contain 96 pairs each. Both use MOS, where higher is better. Within-source ranks use eight reference images per panel. The 4Kdtb bootstrap clusters frames from the same capture sequence, leaving two independent resampling units and limited precision. Radiance values are multiplied by 179 and clipped to 0–1,000 cd/m². The primary route interprets channels as BT.2020. The as-is route interprets them as BT.709 to expose sensitivity to this primary assumption. Local HDR-VDP used 30 PPD on HDdtb and 60 PPD on 4Kdtb. Two CVVDP settings quantify sensitivity to geometry with the same linear HDR display model. [Rousselot et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8320861/)

### HDdtb

| Metric | SROCC | 95% CI | PLCC | Kendall τ-b | Within-source ρ | cnoise ρ | gamut ρ | hevc_cqp ρ | hevc_nocqp ρ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zensim-a (as-is, 203w) | 0.899 | [0.869, 0.926] | 0.912 | 0.726 | 0.895 | 0.857 | 0.396 | 0.937 | 0.856 |
| zensim-b (as-is, 203w) | 0.881 | [0.842, 0.915] | 0.898 | 0.701 | 0.876 | 0.827 | 0.522 | 0.941 | 0.879 |
| zensim-a (BT.2020->709, 203w) | 0.880 | [0.849, 0.909] | 0.900 | 0.698 | 0.881 | 0.870 | 0.389 | 0.933 | 0.851 |
| Moments2-mix60-fit (as-is) | 0.871 | [0.828, 0.907] | 0.883 | 0.680 | 0.882 | 0.833 | 0.478 | 0.949 | 0.859 |
| zensim-b (BT.2020->709, 203w) | 0.865 | [0.826, 0.907] | 0.888 | 0.687 | 0.880 | 0.817 | 0.558 | 0.944 | 0.864 |
| RefMoments2-mix60-fit (as-is) | 0.861 | [0.799, 0.912] | 0.876 | 0.682 | 0.874 | 0.778 | 0.531 | 0.950 | 0.850 |
| CVVDP HDR (BT.2020, panel ppd) | 0.856 | [0.792, 0.905] | 0.863 | 0.664 | 0.850 | 0.798 | 0.215 | 0.894 | 0.843 |
| HDR-VDP-2.2 | 0.850 | [0.799, 0.897] | 0.873 | 0.644 | 0.899 | 0.780 | 0.475 | 0.882 | 0.775 |
| Moments2-mix60-fit (BT.2020->709) | 0.834 | [0.788, 0.884] | 0.845 | 0.645 | 0.856 | 0.839 | 0.519 | 0.949 | 0.846 |
| zensim-c-hdr | 0.821 | [0.734, 0.906] | 0.822 | 0.623 | 0.872 | 0.519 | 0.611 | 0.898 | 0.845 |
| HDR-VDP-3 (BT.2020 Q_JOD) | 0.816 | [0.760, 0.885] | 0.843 | 0.608 | 0.851 | 0.790 | 0.253 | 0.838 | 0.793 |
| RefMoments2-mix60-fit (BT.2020->709) | 0.805 | [0.735, 0.875] | 0.817 | 0.636 | 0.805 | 0.795 | 0.519 | 0.950 | 0.836 |
| CVVDP HDR (BT.2020, 75.4 ppd) | 0.790 | [0.725, 0.833] | 0.832 | 0.607 | 0.758 | 0.853 | 0.185 | 0.939 | 0.916 |
| PU21-PSNR | 0.765 | [0.657, 0.877] | 0.787 | 0.574 | 0.803 | 0.495 | 0.612 | 0.824 | 0.737 |
| Moments2-fit (as-is) | 0.691 | [0.567, 0.820] | 0.733 | 0.527 | 0.692 | 0.493 | 0.553 | 0.945 | 0.860 |
| RefMoments2-fit (as-is) | 0.668 | [0.554, 0.793] | 0.714 | 0.506 | 0.671 | 0.498 | 0.571 | 0.944 | 0.820 |
| Moments2-fit (BT.2020->709) | 0.591 | [0.432, 0.730] | 0.664 | 0.449 | 0.542 | 0.530 | 0.542 | 0.942 | 0.845 |
| RefMoments2-fit (BT.2020->709) | 0.557 | [0.396, 0.693] | 0.641 | 0.410 | 0.496 | 0.497 | 0.550 | 0.938 | 0.795 |

### 4Kdtb

| Metric | SROCC | 95% CI | PLCC | Kendall τ-b | Within-source ρ | hevc_chroma8b ρ | hevc_cqp ρ | hevc_nocqp ρ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zensim-b (as-is, 203w) | 0.874 | [0.816, 0.936] | 0.865 | 0.682 | 0.876 | 0.848 | 0.870 | 0.911 |
| zensim-b (BT.2020->709, 203w) | 0.869 | [0.812, 0.930] | 0.860 | 0.677 | 0.875 | 0.845 | 0.867 | 0.916 |
| zensim-a (as-is, 203w) | 0.867 | [0.805, 0.927] | 0.862 | 0.669 | 0.869 | 0.853 | 0.865 | 0.897 |
| zensim-a (BT.2020->709, 203w) | 0.866 | [0.799, 0.923] | 0.860 | 0.669 | 0.865 | 0.848 | 0.866 | 0.905 |
| PU21-PSNR | 0.855 | [0.825, 0.884] | 0.862 | 0.654 | 0.885 | 0.838 | 0.855 | 0.873 |
| CVVDP HDR (BT.2020, panel ppd) | 0.850 | [0.816, 0.933] | 0.852 | 0.650 | 0.882 | 0.784 | 0.864 | 0.898 |
| zensim-c-hdr | 0.847 | [0.825, 0.941] | 0.845 | 0.648 | 0.871 | 0.842 | 0.831 | 0.908 |
| Moments2-mix60-fit (as-is) | 0.840 | [0.820, 0.912] | 0.844 | 0.635 | 0.871 | 0.825 | 0.831 | 0.877 |
| CVVDP HDR (BT.2020, 75.4 ppd) | 0.839 | [0.804, 0.941] | 0.844 | 0.644 | 0.885 | 0.757 | 0.865 | 0.899 |
| Moments2-fit (as-is) | 0.836 | [0.815, 0.900] | 0.845 | 0.631 | 0.869 | 0.808 | 0.829 | 0.874 |
| RefMoments2-mix60-fit (as-is) | 0.832 | [0.815, 0.902] | 0.836 | 0.623 | 0.872 | 0.813 | 0.824 | 0.861 |
| RefMoments2-fit (as-is) | 0.830 | [0.826, 0.902] | 0.835 | 0.620 | 0.877 | 0.813 | 0.823 | 0.866 |
| Moments2-fit (BT.2020->709) | 0.829 | [0.813, 0.893] | 0.828 | 0.619 | 0.864 | 0.803 | 0.827 | 0.862 |
| Moments2-mix60-fit (BT.2020->709) | 0.826 | [0.809, 0.907] | 0.831 | 0.615 | 0.864 | 0.807 | 0.838 | 0.863 |
| RefMoments2-fit (BT.2020->709) | 0.821 | [0.811, 0.899] | 0.825 | 0.609 | 0.874 | 0.809 | 0.805 | 0.858 |
| RefMoments2-mix60-fit (BT.2020->709) | 0.821 | [0.802, 0.902] | 0.827 | 0.608 | 0.872 | 0.804 | 0.820 | 0.852 |
| HDR-VDP-3 (BT.2020 Q_JOD) | 0.766 | [0.742, 0.901] | 0.773 | 0.573 | 0.872 | 0.797 | 0.749 | 0.760 |
| HDR-VDP-2.2 | 0.761 | [0.761, 0.872] | 0.767 | 0.551 | 0.887 | 0.750 | 0.759 | 0.786 |

### Pooled diagnostic

| Metric | SROCC | 95% CI | PLCC | Kendall τ-b | Within-source ρ | cnoise ρ | gamut ρ | hevc_chroma8b ρ | hevc_cqp ρ | hevc_nocqp ρ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zensim-a (as-is, 203w) | 0.882 | [0.842, 0.918] | 0.887 | 0.694 | 0.882 | 0.857 | 0.396 | 0.853 | 0.912 | 0.899 |
| zensim-b (as-is, 203w) | 0.877 | [0.837, 0.917] | 0.882 | 0.689 | 0.876 | 0.827 | 0.522 | 0.848 | 0.916 | 0.910 |
| zensim-a (BT.2020->709, 203w) | 0.875 | [0.832, 0.913] | 0.879 | 0.683 | 0.873 | 0.870 | 0.389 | 0.848 | 0.910 | 0.897 |
| zensim-b (BT.2020->709, 203w) | 0.869 | [0.823, 0.915] | 0.875 | 0.681 | 0.878 | 0.817 | 0.558 | 0.845 | 0.913 | 0.911 |
| Moments2-mix60-fit (as-is) | 0.854 | [0.824, 0.897] | 0.863 | 0.658 | 0.876 | 0.833 | 0.478 | 0.825 | 0.906 | 0.893 |
| RefMoments2-mix60-fit (as-is) | 0.844 | [0.805, 0.894] | 0.855 | 0.649 | 0.873 | 0.778 | 0.531 | 0.813 | 0.902 | 0.880 |
| Moments2-mix60-fit (BT.2020->709) | 0.831 | [0.800, 0.875] | 0.838 | 0.634 | 0.860 | 0.839 | 0.519 | 0.807 | 0.908 | 0.877 |
| CVVDP HDR (BT.2020, panel ppd) | 0.826 | [0.765, 0.900] | 0.828 | 0.633 | 0.866 | 0.798 | 0.215 | 0.784 | 0.862 | 0.878 |
| CVVDP HDR (BT.2020, 75.4 ppd) | 0.822 | [0.765, 0.887] | 0.838 | 0.628 | 0.821 | 0.853 | 0.185 | 0.757 | 0.908 | 0.904 |
| RefMoments2-mix60-fit (BT.2020->709) | 0.816 | [0.772, 0.862] | 0.822 | 0.621 | 0.839 | 0.795 | 0.519 | 0.804 | 0.899 | 0.869 |
| zensim-c-hdr | 0.808 | [0.759, 0.872] | 0.810 | 0.602 | 0.871 | 0.519 | 0.611 | 0.842 | 0.867 | 0.867 |
| PU21-PSNR | 0.803 | [0.709, 0.863] | 0.814 | 0.603 | 0.844 | 0.495 | 0.612 | 0.838 | 0.832 | 0.840 |
| Moments2-fit (as-is) | 0.774 | [0.653, 0.847] | 0.785 | 0.591 | 0.780 | 0.493 | 0.553 | 0.808 | 0.908 | 0.893 |
| HDR-VDP-3 (BT.2020 Q_JOD) | 0.772 | [0.687, 0.872] | 0.779 | 0.571 | 0.861 | 0.790 | 0.253 | 0.797 | 0.745 | 0.793 |
| RefMoments2-fit (as-is) | 0.759 | [0.630, 0.836] | 0.770 | 0.575 | 0.774 | 0.498 | 0.571 | 0.813 | 0.899 | 0.873 |
| Moments2-fit (BT.2020->709) | 0.715 | [0.539, 0.807] | 0.742 | 0.544 | 0.703 | 0.530 | 0.542 | 0.803 | 0.904 | 0.876 |
| RefMoments2-fit (BT.2020->709) | 0.696 | [0.506, 0.792] | 0.728 | 0.522 | 0.685 | 0.497 | 0.550 | 0.809 | 0.889 | 0.862 |
| HDR-VDP-2.2 | 0.510 | [0.403, 0.870] | 0.518 | 0.340 | 0.893 | 0.780 | 0.475 | 0.750 | 0.553 | 0.315 |

## SI-HDR · 324 ranked reconstructions

The comparison covers 27 scenes, two exposure clips (95 and 97), and six reconstructions per block. Reference exposure uses the reciprocal of the percentile of max RGB. Reference and reconstructions are mapped to a 100 cd/m² linear scale and clipped to 1,000 cd/m², with a centered crop where DR-TMO dimensions differ. HDR-VDP and the matched CVVDP row use 77 PPD. The bootstrap clusters the two exposures by scene. Each JOD panel was interpreted within its own study block. [SI-HDR study](https://www.cl.cam.ac.uk/research/rainbow/projects/sihdr_benchmark/)

| Metric | SROCC | 95% CI | PLCC | Kendall τ-b | Within-source ρ | Within-block 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Display-nits RMSE | 0.448 | [0.333, 0.574] | 0.558 | 0.308 | 0.739 | [0.677, 0.803] |
| PU21-PSNR | 0.425 | [0.309, 0.547] | 0.558 | 0.289 | 0.725 | [0.642, 0.805] |
| RefMoments2-mix60-fit | 0.395 | [0.271, 0.526] | 0.541 | 0.265 | 0.716 | [0.636, 0.790] |
| Moments2-mix60-fit | 0.407 | [0.281, 0.537] | 0.539 | 0.271 | 0.714 | [0.642, 0.784] |
| Moments2-fit | 0.473 | [0.364, 0.594] | 0.567 | 0.328 | 0.712 | [0.630, 0.787] |
| RefMoments2-fit | 0.478 | [0.373, 0.596] | 0.582 | 0.332 | 0.711 | [0.621, 0.791] |
| HDR-VDP-2.2 (ppd=77) | 0.342 | [0.207, 0.496] | 0.548 | 0.217 | 0.643 | [0.565, 0.717] |
| zensim-a (203w) | 0.332 | [0.195, 0.466] | 0.465 | 0.208 | 0.642 | [0.552, 0.725] |
| zensim-b (203w) | 0.313 | [0.174, 0.463] | 0.466 | 0.197 | 0.625 | [0.539, 0.711] |
| zensim-c-hdr | 0.347 | [0.230, 0.479] | 0.558 | 0.228 | 0.619 | [0.539, 0.693] |
| CVVDP HDR (77 ppd) | 0.405 | [0.290, 0.527] | 0.548 | 0.266 | 0.570 | [0.485, 0.660] |
| CVVDP HDR (75.4 ppd) | 0.404 | [0.289, 0.526] | 0.548 | 0.265 | 0.570 | [0.485, 0.660] |
| HDR-VDP-3 (ppd=77 Q_JOD) | 0.367 | [0.249, 0.489] | 0.548 | 0.231 | 0.519 | [0.436, 0.603] |
