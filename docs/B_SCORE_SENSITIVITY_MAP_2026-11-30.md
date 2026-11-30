# Zensim B score sensitivity maps

The research `custom-profiles` feature adds two optional B diffmaps.
`BScoreSensitivity` differentiates D1's calibrated scalar at the current
candidate. `BLinearLossSensitivity` uses a caller-supplied linear loss on the
same 288 inputs. Both modes return the canonical B scalar and run on explicit request.

The first pass collects the candidate's pooled statistics. The second applies
feature derivatives to B's mean, RMS, fourth-root, saliency ratio and
texture-loss pools, including the reference fragility products. It evaluates
those coefficients against the same moment and Haar terms used by the score.
Each coarse contribution is shared across the visible pixels of its
footprint. Signed sums preserve its contribution at clipped edges. Use signed
sums when binning this map over coding regions.

## Ranking physical JPEG XL edits

The replay used ten E12 anchors from five open sources at two distances.
Four anchors were FIT and six were development. The frozen final split
stayed closed. Each anchor has eight archived single-quadrant AC quantizer
edits at reciprocal steps. Improvement is the decoded score difference
between the two edits. Prediction uses the unedited anchor's map in four
nominal quadrants. Transforms crossing a midpoint can contribute pixels to
both predicted bins. Both float readers yield the same table.

| Map | B pairwise order | Best B region | SSIMULACRA2 pairwise order | Best SSIMULACRA2 region |
| --- | ---: | ---: | ---: | ---: |
| Stock B, L1 | 41/60 | 6/10 | 38/60 | 7/10 |
| Stock B, L4 | 41/60 | 7/10 | 42/60 | 8/10 |
| B MLP sensitivity, signed sum | 50/60 | 8/10 | 51/60 | 10/10 |
| Directed Moments2 linear sensitivity, signed sum | 53/60 | 10/10 | 50/60 | 8/10 |

Both sensitivity maps put the strongest region in their top two on all ten
anchors for both judges. Dividing the map prediction and the observed score
gain by each region's measured byte span gives pairwise accuracy of
40/60 and 41/60 on B for the MLP and linear maps, and 36/60 and 37/60 on
SSIMULACRA2. The stock L1 control gave 33/60 and 27/60 respectively.
The three local map modes returned bit-identical B scores on every anchor.
The largest absolute difference from the independently archived B anchor
score was 0.0000161 points after matching reference transfer and reader.

## Fixed-byte postpass

Each map proposed one AC region to tighten and one to relax using measured
local rate slopes. The experiment allowed one further step from the observed
size error. The stock, linear, and MLP proposals each improved **0/10**
anchors at or below the anchor's byte count on either judge with agreement
from both readers. The measured B-slope control improved **1/10** on B and
**2/10** on SSIMULACRA2. These are terminal changes from fixed anchor streams.
The next in-loop comparison should use the maps to shortlist edits and accept
moves based on measured bytes and decoded score.

The example `b_map_regions` replays the map side of this check from packed
IEC sRGB8 reference bytes, a big-endian linear-sRGB PFM decode, and the
study's 288 linear coefficients. It prints the B score and region reductions.
With one 4000×3000 archived JPEG XL decode, peak RSS of separate comparator
processes was 634 MiB for stock, 635 MiB for MLP and 635 MiB for linear.
This boundary includes input loading, reference preparation and map creation.
