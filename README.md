# groundtruth

groundtruth finds aircraft and ships in satellite images. It fine-tunes two ResNet-18
classifiers in Python on public tile datasets and exports them to ONNX. A Rust library and
command-line tool then classify single tiles, or slide a window across a whole scene and
report where each plane or ship is and how sure the model is. At airports a plane detector
goes further: it marks every plane of a whole scene with a box of its own, and finds 614 of
the 625 planes at [eight airports it never saw](#trained-on-22-more-airports).

**Try it:** [demo on Hugging Face](https://huggingface.co/spaces/stefanlojka/groundtruth)
(or [full window](https://stefanlojka-groundtruth.static.hf.space)), with four scored
example scenes, and your own images scanned in the browser; no installation or sign-in.

![Aircraft detected at San Francisco International Airport](docs/planes-scan.jpg)

*Aircraft found by `groundtruth scan` in a 3 m per pixel scene of San Francisco
International Airport.*

## Results

Metrics come from the held-out test split and are computed with the exported ONNX models:
the same files the Rust runtime loads.

| Model  | Test tiles (positive) | Accuracy | Precision | Recall | F1     |
| ------ | --------------------- | -------- | --------- | ------ | ------ |
| planes | 5,036 (1,152)         | 0.9950   | 0.9887    | 0.9896 | 0.9892 |
| ships  | 559 (118)             | 1.0000   | 1.0000    | 1.0000 | 1.0000 |

The ship test split is small: read its result as "no errors in 559 tiles", not as a perfect
model. Training takes about three minutes for planes and under one minute for ships on an
Apple M1 Pro.

![Ships detected in San Francisco Bay](docs/ships-scan.jpg)

*Ships found in San Francisco Bay. Ships in open water are found reliably; ships moored
along a quay are often missed (see [known limitations](#known-limitations)).*

### Whole airport scenes

Tile metrics say how well a model answers "is there a plane in this tile?", not how many
planes a scan of a scene finds. [RarePlanes](https://www.cosmiqworks.org/rareplanes/)
labels every aircraft in 253 WorldView-3 scenes of airports. `scripts/rareplanes.py`
fetches them (3.9 GB) and averages them down to 3 m pixels. `scripts/evaluate_scenes.py`
then scans the 66 test scenes and pairs each detection with at most one plane. Planes
shorter than 20 m are 3 to 6 pixels across at 3 m: they are neither expected nor counted
against a detection.

| Model                                   | Recall | Precision | Average precision | Planes parked side by side found |
| --------------------------------------- | ------ | --------- | ----------------- | -------------------------------- |
| planes classifier, sliding window       | 0.29   | 0.86      | 0.37              | 7%                               |
| plane detector                          | 0.95   | 0.97      | 0.98              | 94%                              |

The 1,677 planes of the test scenes include 493 parked within 45 m of another, as at a
gate; the classifier finds 33 of them. It also misses many planes standing alone. The
shrunk WorldView-3 scenes are about three times darker than the PlanetScope tiles it
learned from, so the table likely understates it on its own imagery, where it finds 40
of 42 labeled planes (below).

The plane detector (`gt-train train-detector`, `python/groundtruth/detector.py`) marks
each plane's center and box size every 2 px, CenterNet-style, over a whole scene at once:
the 66 test scenes take 37 s on an M1 Pro, where the sliding window takes about a minute
for one 1,820 × 1,607 px scene. It learns from 151 of the 187 RarePlanes training scenes
(the other 36, of 13 airports, pick its epoch and threshold) and from mosaics of PlanesNet
training tiles. On the 37 test scenes of airports with no training scene, recall and
precision are both 0.97.

In real PlanetScope scenes it finds fewer planes than the classifier. PlanesNet's scenes 1
and 2 supplied only test tiles: of the 42 planes labeled in them, the detector finds 29, the
classifier 40. It misses white planes on bright concrete, which PlanetScope renders hazier
and softer than shrunk WorldView-3 imagery. Scene 3's tiles are in PlanesNet's training
split, so it is no test of either model. The detector that later learned from [EarthView
airports too](#trained-on-22-more-airports), the one in the command-line tool, finds 32 of
the 42. For PlanetScope images, `scan` with the classifier is still the better choice.

Training it on PlanetScope scenes too helps a little. No public PlanetScope scenes label
every plane, so `scripts/planet_labels.py` lets the two models do it: a plane is where one
is sure and the other half sure. Only PlanesNet's scene 4, a desert aircraft storage field,
holds planes and is free to label; ShipsNet's eight harbor scenes add PlanetScope ground.
On average over two training runs each, the detector then finds 3 more of the 42 planes
at the same number of other detections, while its AP on the RarePlanes test scenes drops
from 0.98 to 0.97. Neither count of other detections is a count of mistakes: only some planes
in PlanesNet's scenes are labeled, and many of the others the detector marks are planes.

### Eight airports in EarthView images

The detector's first test away from RarePlanes: one scene each of eight airports that are
not in RarePlanes, 5 × 5 km of Satellogic's [EarthView](https://registry.opendata.aws/satellogic-earthview/)
images from July to December 2022, shrunk from 1 m to 3 m. The detector has seen no
EarthView image, and its threshold is the one picked on RarePlanes.

| Airport       | Planes | Found | Recall | Other detections | Precision |
| ------------- | ------ | ----- | ------ | ---------------- | --------- |
| Denver        | 118    | 107   | 0.91   | 2                | 0.98      |
| Johannesburg  | 117    | 111   | 0.95   | 0                | 1.00      |
| Tokyo Haneda  | 106    | 103   | 0.97   | 1                | 0.99      |
| Dubai         | 97     | 84    | 0.87   | 0                | 1.00      |
| São Paulo     | 68     | 66    | 0.97   | 0                | 1.00      |
| Lisbon        | 59     | 58    | 0.98   | 1                | 0.98      |
| Vancouver     | 40     | 34    | 0.85   | 2                | 0.94      |
| Auckland      | 20     | 19    | 0.95   | 0                | 1.00      |
| **All eight** | 625    | 582   | 0.93   | 6                | 0.99      |

Average precision over all eight is 0.99. By size, taken from each box's longer side, the
detector finds 134 of 156 planes under 35 m (0.86), 259 of 266 from 35 to 50 m (0.97) and
189 of 203 of 50 m and more (0.93).

- **The largest planes.** 11 of Dubai's 13 misses have boxes of 68 to 76 m, of 54 that
  large there. Each gets a detection, but with a score of 0.22 to 0.50, under the threshold
  of 0.52.
- **Small jets parked wing to wing.** 8 of Denver's 11 misses are regional jets of about
  26 m at one concourse.
- **Planes in motion.** The satellite takes its colors one after another, so a plane taking
  off or landing shows as three colored copies. Four such planes are missed, others found.
- **Shadow and snow.** Vancouver's scene has snow and long shadows, and its six misses
  stand in a building's shadow or on snow.

Every labeled plane gets a detection at some score above 0.05: the misses are a matter of
the threshold, or of one detection standing for two neighbors. The six other detections are
trucks and a dark spot at Denver, jet bridges at Haneda and Vancouver, a plane's shadow at
Vancouver and a structure at Lisbon.

**How the scenes were labeled.** The planes were boxed by eye on the 1 m pictures before the
detector ran on any of these scenes, and the boxes were then reviewed in the labeling page.
A plane counts from about 26 m, since sizes read from a picture are good to a few meters;
122 smaller or unclear objects (business jets, light planes, helicopters, wrecks) are marked
as neither expected nor counted against a detection.

The labels had gaps. In the first run the detector found 579 of 621 planes with 12 other
detections (recall 0.93, precision 0.98, average precision 0.99), and six of those 12 were
on aircraft the labels lacked, away from the aprons: four planes of 34 m and more, one of
about 20 m and a fire-training mock-up. The four were added as planes and the other two as
objects to ignore; each scene's file lists what was added.

Later all eight scenes were labeled a second time without looking at the first labels.
The two passes differ on 18 of 632 aircraft that either calls a plane, 13 of them on
whether the aircraft reaches 26 m. Three labels changed, which gives the table above: a
stored aircraft at São Paulo that the first pass lacked is a plane now, an aircraft of
about 21 m at Lisbon is no longer one, and a business jet at Dubai was added as an object
to ignore. Both passes are by the same labeler.
Planes that the labeling, the detector and the second pass all missed are in neither count,
so recall may be lower than measured.

The 30 scenes and their labels are published as the
[groundtruth-airports](https://huggingface.co/datasets/stefanlojka/groundtruth-airports) dataset;
`scripts/build_dataset.py` assembles it from `data/earthview/3m`, with more days of some
of the airports from the folder given as `--days`. With `--kinds` it adds a `kind` to the
455 aircraft set aside at the training airports: what each was called by eye for
[the every-aircraft detector](#a-detector-taught-every-aircraft), `small`, `near` (too near
26 m to call), `tiny` or `unclear`. The boxes and the labels themselves stay as they were.
With `--later` it adds the scenes of the folders given as `test_later/`, with a section of
their own on the card: the 12 scenes of
[the seven fresh airports](#seven-fresh-airports-and-a-size-step) and of
[the third set](#a-third-set-and-the-published-detector-stays), which one labeler made once
and a second person reviewed without a change. They stay out of the 30 airports' numbers.

```sh
uv run python scripts/evaluate_scenes.py --detector models/plane_detector.pt --scenes data/earthview/3m
```

### Trained on 22 more airports

The same network, trained the same way on the RarePlanes scenes and on EarthView scenes of
22 other airports (2,068 planes) together. Four of those airports (Jeddah, Los Angeles,
Chicago O'Hare and San Francisco) are held back with the RarePlanes ones to pick the epoch
and the threshold, 0.53. The eight test airports were measured once, after that.

| Airport       | Planes | Found before | Found now | Other detections before | Now |
| ------------- | ------ | ------------ | --------- | ----------------------- | --- |
| Denver        | 118    | 107          | 113       | 2                       | 0   |
| Johannesburg  | 117    | 111          | 117       | 0                       | 0   |
| Tokyo Haneda  | 106    | 103          | 105       | 1                       | 2   |
| Dubai         | 97     | 84           | 97        | 0                       | 0   |
| São Paulo     | 68     | 66           | 68        | 0                       | 0   |
| Lisbon        | 59     | 58           | 58        | 1                       | 1   |
| Vancouver     | 40     | 34           | 36        | 2                       | 2   |
| Auckland      | 20     | 19           | 20        | 0                       | 0   |
| **All eight** | 625    | 582          | 614       | 6                       | 5   |

Recall rises from 0.93 to 0.98 at a precision of 0.99, and average precision from 0.994 to
0.997. By size it finds 150 of 156 planes under 35 m (0.96, from 0.86), 262 of 266 from 35
to 50 m (0.98, from 0.97) and 202 of 203 of 50 m and more (from 0.93): Dubai's largest
planes and most of Denver's regional jets are found now. Vancouver, under snow and long shadows, stays the
hardest at 0.90.

On the 66 RarePlanes test scenes average precision stays at 0.98, and it finds 1,596 of
1,677 planes, where it found 1,601. Its other detections there rise from 45 to 69
(precision 0.96, from 0.97): runway crosses, snow patches and clouds that scored just under
the threshold before, and a few aircraft the labels lack. A second training with another
seed gives the same picture: 612 of 625 planes at the test airports with 7 other
detections, where the second seed of the earlier training finds 592.

The 22 training scenes were first marked by the earlier detector and then corrected by eye
on the 1 m pictures: marks on jet bridges, runway markings, roofs and shadows removed,
planes it doubted or missed added, and 400 small or unclear aircraft set aside. Planes
that both the detector and the correction missed are labeled as ground.

A second, blind pass over the training scenes later changed 43 of these labels: three marks
on jet bridges and a building were removed, and 40 aircraft that read under about 22 m or
are unclear, half of them business jets at Las Vegas, were set aside. A detector trained
again on the changed labels is no better: with the two seeds used before it finds 604 and
610 of the 625 planes at the test airports, with 7 and 5 other detections, where the
trainings on the labels as they were find 614 and 612, with 5 and 7. Average precision is
0.997 for both, as for the published detector. The published detector therefore stays the
one trained on the labels as they were; the published labels carry the changes.

This is the detector that [`groundtruth planes`](#command-line) and the web demo run:
`plane_detector.onnx` in the demo's models, and in releases from 0.5.0. In the eight test
scenes the Rust tool finds what the Python code these numbers were measured with finds: the
same 668 detections, those on aircraft set aside included, each within 0.0001 px and with
its score within 0.000002.

### Seven days at Tokyo Haneda

A first count over time. EarthView has Haneda, one of the test airports, on eight days from
August to December 2022, and `scripts/plane_counts.py` runs the detector on each day's
scene. Each day's images cover a different part of the 5 × 5 km, so it counts only the
detections on ground that every day's scene shows. The scene of 15 August lies under cloud
and haze and is left out. The other seven share 86% of the scene, 21.5 km²: the airfield
without its southeast corner, where two to four more planes stood on the two days looked at.

| Day (2022)            | Local time | Detections | Planes | Under 26 m | Not aircraft | Planes missed |
| --------------------- | ---------- | ---------- | ------ | ---------- | ------------ | ------------- |
| Saturday 12 November  | 10:06      | 108        | 103    | 3          | 2            | 1             |
| Saturday 19 November  | 10:14      | 111        |        |            |              |               |
| Sunday 27 November    | 10:13      | 107        |        |            |              |               |
| Thursday 8 December   | 10:13      | 115        |        |            |              |               |
| Thursday 15 December  | 10:14      | 124        | 123    | 1          | 0            | 1             |
| Wednesday 28 December | 14:32      | 104        | 102    | 1          | 1            | 0             |
| Thursday 29 December  | 10:09      | 111        |        |            |              |               |

The last four columns say what a day's detections are on, and how many planes have none,
on the three days that were checked. 12 November is the test scene above, labeled before the
detector ran. On 15 and 28 December, the highest and the lowest count, each detection was
looked at on the 1 m picture and the airfield searched for planes without one. That is a
weaker check: it starts from the detector's marks, and a plane the detector missed is
easier to overlook than in a scene labeled from nothing.

On the checked days the count is 0 to 4 above the planes of 26 m and more on that ground
(104, 124 and 102). The seven counts run from 104 to 124, with a median of 111, and the
difference between the two ends is real: 124 planes against 102.

What this doesn't show:

- **What is usual.** Seven days in seven weeks are too few to call a day unusual, so
  nothing is flagged.
- **Day against time of day.** Six scenes were taken around 10:10 local time and one at
  14:32, and that one has the lowest count.
- **Planes out of sight.** Planes in hangars are not counted, and nothing here looks for
  clouds: a cloudy day has to be found by eye and left out with `--without`.
- **Small aircraft.** The count includes the one to three business jets under 26 m that the
  detector marks each checked day.

```sh
uv run --group rareplanes python scripts/earthview.py captures HND    # the days
uv run --group rareplanes python scripts/earthview.py fetch HND 2022-12-15 --data-dir data/earthview_series
uv run --group rareplanes python scripts/earthview.py prepare HND 2022-12-15 --data-dir data/earthview_series
uv run python scripts/plane_counts.py HND data/earthview/3m/test data/earthview_series/3m/test --without 2022-08-15
```

The seven other days are 1.2 GB to download. Prepared, they are in the `days/` folder of the
[groundtruth-airports](https://huggingface.co/datasets/stefanlojka/groundtruth-airports)
dataset, with the check of the two December days, and the last command gives the table
above on that dataset's `test` and `days` folders.

### Four more airports on other days

Whether Haneda's result holds elsewhere. Denver, São Paulo, Vancouver and Johannesburg are
test airports too, and EarthView has each on one to three more days of October to December
2022 that cover the scene. Three predictions were written down before the nine days were
downloaded:

- **A.** A day's count is within 10% of the planes of 26 m and more on that ground.
- **B.** At most three of a day's detections are on something that is no aircraft.
- **C.** Where a day's count differs from the labeled day's by more than 10, the planes
  differ in the same direction.

Each new scene was looked at whole before the detector ran. Three have cloud or cloud
shadow over an apron and are left out: Denver on 30 October, São Paulo on 16 and 24 October.
One new day per airport was then checked as Haneda's two were: each detection looked at on
the 1 m picture, the airfield searched for planes without one. With the labeled days, every
airport's highest and lowest count is checked.

| Airport, ground shared | Day (2022)             | Local time | Detections | Planes | Smaller or unclear | Not aircraft | Planes missed |
| ---------------------- | ---------------------- | ---------- | ---------- | ------ | ------------------ | ------------ | ------------- |
| Denver, 89%            | Monday 24 October      | 12:11      | 95         | 91     | 4                  | 0            | 4             |
|                        | Wednesday 9 November * | 13:37      | 116        | 113    | 3                  | 0            | 5             |
|                        | Wednesday 7 December   | 13:26      | 95         |        |                    |              |               |
| São Paulo, 94%         | Sunday 23 October *    | 10:09      | 72         | 68     | 4                  | 0            | 0             |
|                        | Thursday 27 October    | 10:09      | 65         | 64     | 1                  | 0            | 0             |
| Vancouver, 84%         | Saturday 8 October     | 12:51      | 82         | 67     | 14                 | 1            | 0             |
|                        | Saturday 19 November   | 10:49      | 60         |        |                    |              |               |
|                        | Sunday 4 December *    | 11:53      | 43         | 33     | 8                  | 2            | 4             |
| Johannesburg, 87%      | Saturday 5 November    | 10:06      | 140        | 117    | 23                 | 0            | 0             |
|                        | Saturday 24 December * | 10:03      | 137        | 117    | 20                 | 0            | 0             |

The starred days are the test scenes, labeled before the detector ran. The last four columns
say what a day's detections are on, and how many planes of 26 m and more have none.

- **A failed as a general statement.** It holds at Denver (95 detections, 95 planes) and at
  São Paulo (65 and 64). At Vancouver the count is 82 against 67 planes, and at Johannesburg
  140 against 117: both airports have rows of turboprops, regional and business jets under
  26 m, and the detector marks them too. The labeled days say the same, 137 against 117 at
  Johannesburg and 43 against 37 at Vancouver. So the count is a count of the aircraft the
  detector can see, 16 to 22% above the planes of 26 m and more at these two airports.
- **B held.** Of the 382 detections on the four checked days, one is on no aircraft: a
  building's bright roof among trees at Vancouver.
- **C held where it could be judged.** Denver's count is 95 against the labeled day's 116,
  and its planes 95 against 118. Vancouver's is 82 against 43, its planes 67 against 37.
  The two days of São Paulo and of Johannesburg differ by less than 10 detections.
- **The misses are of one kind.** Denver's four are regional jets of about 26 m at the
  concourse where they park wing to wing, as on the labeled day. No plane without a
  detection was found at the other three airports.

What this doesn't show:

- **Where 26 m lies.** 18 of the aircraft set aside, 13 of them at Johannesburg, are 23 to
  25 m by eye and too close to call from a 1 m picture. If all of them count as planes,
  Vancouver's count is still 11 above its planes and Johannesburg's 10, which is inside
  A's 10% only at Johannesburg.
- **A count of planes by size.** The detector gives each detection a box as well, which
  the count doesn't use. Whether a size from it can leave the small aircraft out is
  [tested below](#a-size-for-each-detection).
- **The other new days.** Denver on 7 December and Vancouver on 19 November are counts
  only. The checks start from the detector's marks, the weaker kind of check.
- **What is usual.** Two or three days an airport, at different times of day and on
  different days of the week, are too few to call a day unusual. Vancouver's count falls
  from 82 to 43 in eight weeks, and whether that is the season, the hour or the day is
  open.

The nine days are 1.7 GB to download, with `DEN`, `GRU`, `YVR` or `JNB` in the commands
above; the three cloudy days go after `--without`. Prepared, they are in the `days/` folder
of the [groundtruth-airports](https://huggingface.co/datasets/stefanlojka/groundtruth-airports)
dataset too, with the four checks and a note in each cloudy day's record.

### A size for each detection

The count takes in aircraft under 26 m because nothing tells it how large a detection is.
The detector does predict an upright box for each one, so the first try was that box. On
the 22 training airports it doesn't do: a plane turned 45° has a box 0.7 times its length,
and at the best cut of the box's longer side 56 of 147 detections on aircraft set aside
are still over it.

**The heading.** For body and wings at right angles, the box's longer side divided by the
larger of |cos| and |sin| of the plane's heading is the larger of length and wingspan,
whatever the turn. The heading is read from the scene: the line through the detection's
center along which the scene differs most from its surroundings, tried every 3°. Body or
wings, either will do. On the 66 RarePlanes test scenes, which the detector never trained
on and whose planes have true lengths, this size is within 10% of the length for 62% of
1,794 detections, where the box's longer side is for 53%.

**The cut** is set on the training airports, where as many detections on planes fall
under it as detections on set-aside aircraft lie over it: 25.75 m, with 52 of 2,002 and 53
of 147. That is a weak measure, and was known to be before the test. On RarePlanes the
share of detections over the cut is 19% for planes of 20 to 23 m, 62% for 23 to 26 m, 66%
for 26 to 29 m and 95% for 29 to 35 m: it tells under 23 m from over 29 m and little in
between, where the regional types are.

**The test**, run once with size and cut fixed, on every labeled or checked day of the
test airports. Written down before it: on the four days of Vancouver and Johannesburg the
sized count is within 10% of the planes; at most 5% of the detections on planes fall under
the cut; at least half of those on aircraft set aside as smaller do.

| Airport      | Day (2022)    | Detections | At the cut or over | Planes | On planes, kept | On aircraft set aside, kept |
| ------------ | ------------- | ---------- | ------------------ | ------ | --------------- | --------------------------- |
| Tokyo Haneda | 12 November * | 108        | 107                | 104    | 103 of 103      | 2 of 3                      |
|              | 15 December   | 124        | 122                | 124    | 122 of 123      | 0 of 1                      |
|              | 28 December   | 104        | 103                | 102    | 101 of 102      | 1 of 1                      |
| Denver       | 24 October    | 95         | 87                 | 95     | 87 of 91        | 0 of 4                      |
|              | 9 November *  | 116        | 112                | 118    | 112 of 113      | 0 of 3                      |
| São Paulo    | 23 October *  | 72         | 68                 | 68     | 68 of 68        | 0 of 4                      |
|              | 27 October    | 65         | 64                 | 64     | 64 of 64        | 0 of 1                      |
| Vancouver    | 8 October     | 82         | 73                 | 67     | 66 of 67        | 6 of 14                     |
|              | 4 December *  | 43         | 41                 | 37     | 33 of 33        | 6 of 8                      |
| Johannesburg | 5 November    | 140        | 118                | 117    | 109 of 117      | 9 of 23                     |
|              | 24 December * | 137        | 119                | 117    | 109 of 117      | 10 of 20                    |
| Auckland     | 14 October *  | 22         | 20                 | 20     | 20 of 20        | 0 of 2                      |
| Dubai        | 3 December *  | 102        | 101                | 97     | 97 of 97        | 4 of 5                      |
| Lisbon       | 31 July *     | 62         | 58                 | 59     | 56 of 58        | 1 of 3                      |

Starred days are labeled from nothing, the others checked from the detector's marks. The
seven detections on no aircraft are all over the cut.

- **The first failed, by one day.** Vancouver's snow day has 41 at the cut or over against
  37 planes, 10.8% over. The other three days are 9.0%, 0.9% and 1.7% over, where the plain
  count is 16 to 22% over on all four.
- **The second held.** 26 of 1,173 detections on planes fall under the cut, 2.2%.
- **The third held.** 44 of 74 detections on aircraft set aside as smaller fall under it,
  and 9 of the 18 on aircraft too near 26 m to call.

One prediction failed, so by what was written beforehand the plain count stays the count
and `plane_counts.py` counts as before. Over the 14 days the count's distance from the
planes sums to 87 and the sized count's to 38.

What this doesn't show:

- **A right count at Johannesburg.** Its near-exact figures are two errors that cancel: 8
  planes dropped and 9 or 10 smaller aircraft kept, each day.
- **A gain everywhere.** Denver has few small aircraft to drop, and the cut takes 4 and 1
  of its planes: it goes from level and 2 under the planes to 8 and 6 under.
- **A sharper size.** With the labeled boxes in place of the predicted ones the training
  airports give no better cut. A size good to a tenth and labels made by eye can't agree
  closer at a line that runs through the middle of the regional types.

### The planes Denver misses

Denver's misses were put down to small jets parked wing to wing, with one detection
perhaps standing for two neighbors. For the detector in use that second part is wrong.
Each of the nine planes missed on Denver's two days has a detection of its own within 4 m
of its middle, scoring 0.26 to 0.48 where the threshold is 0.53. Seven are regional jets
of about 26 m; in the same row of the same jets, parked the same way, others are found.

A tenth was no miss. On both days one plane at the north concourse has a detection
scoring 0.87 that the count dropped. Its center lies on a pixel that is black in the
scene of 7 December, and the count took every black pixel for ground a capture doesn't
show. Now only the black that reaches a scene's edge is. Denver's two counts rose by one
each; no other figure of the five airports changed, and the tables above are with the fix.

The score rises with a plane's size. At the labeled planes of the eight test airports its
median is 0.73 for boxes of 24 to 27 m, 0.84 for 30 to 35 m and 0.93 for 50 m and more.
So the smallest planes that count sit nearest the threshold: 25 of 28 with boxes of 24 to
27 m are over it, and the three under it are Denver's. A neighbor within 30 m takes a
little more: 16 of 18 planes with a box under 30 m are found there, against 40 of 42
farther apart.

Nothing is changed for it. A lower threshold would find these jets and count more small
aircraft: 13 of the 17 set-aside aircraft with boxes of 24 to 27 m are over the threshold
already. The score does two jobs, saying that something is an aircraft and that it is
large enough, and near 26 m the second pulls it down. A detector taught every aircraft it
can see, with the size left to a second step, would not have that pull. It needs labels
for the small aircraft; the next section tries it.

### A detector taught every aircraft

The try: a network with a sixth output. Its first output is taught the center of every
aircraft of 15 m and more, and the new one says whether the aircraft there is a plane that
counts, 26 m and more. The score is the product of the two, so everything downstream reads
it as before.

The labels came first. RarePlanes gives each aircraft's length. On the 22 EarthView
training airports the 455 aircraft set aside were each called by eye on the 1 m picture:
277 small (about 15 to 23 m, helicopters among them), 50 too near 26 m to call, 39 under
about 15 m, and 89 that are wrecks, exhibits, hidden or in motion. Small aircraft are
taught as aircraft that are not large. Those too near to call are taught as aircraft, with
no size. The rest are left out, as all 455 were before. The 505 places where the published
detector scores 0.2 or more on no label were looked at as well: none is clearly an
aircraft of 15 m or more, so the labels already hold the aircraft a detector sees.

Training was the published detector's otherwise: the same scenes, mosaics and settings,
two seeds, the epoch and threshold picked on the validation airports. There a detection on
a small aircraft counts as false. Four predictions for the first seed were written down
before training, with the rule that the new detector takes the published one's place only
if the first three hold. The eight test airports were read once, after both detectors and
their thresholds were fixed.

| | Published | Seed 0 | Seed 1 |
|---|---|---|---|
| Planes found of 625 at the eight test airports | 614 | 606 | 606 |
| Detections on no labeled aircraft | 5 | 5 | 10 |
| Detections on aircraft set aside | 49 | 30 | 27 |
| Vancouver, count over the planes, 8 Oct and 4 Dec | 22.4%, 16.2% | 4.5%, 5.4% | 7.5%, 16.2% |
| Johannesburg, 5 Nov and 24 Dec | 19.7%, 17.1% | 7.7%, 3.4% | 6.8%, 2.6% |
| Planes missed on Denver's two days | 9 | 14 | 12 |
| Count's distance from the planes, summed over 14 days | 87 | 48 | 51 |
| RarePlanes test: planes of 26 m and more found, of 1,494 | 1,444 | 1,412 | 1,406 |
| RarePlanes test: detections on smaller aircraft | 351 | 64 | 56 |

- **The first held, at its bound.** At least 606 planes found and at most 10 detections on
  no labeled aircraft were predicted: 606 and 5.
- **The second failed.** At most 25 detections on aircraft set aside were predicted, half
  of 49: there are 30.
- **The third held for the first seed.** On the four days of Vancouver and Johannesburg
  the count is 3.4 to 7.7% over the planes, where within 10% was predicted. The second seed
  is 16.2% over on Vancouver's 4 December.
- **The fourth failed, the wrong way.** At most 5 planes missed on Denver's two days were
  predicted, where 9 are missed now: 14 are.

So the published detector stays, and nothing of this is in the package or the models.

What the new detector does is a trade. Over the 14 checked days its detections on smaller
aircraft fall from 92 to 46 and the planes it misses rise from 16 to 34. The distance of
48 is partly the two errors canceling: on Johannesburg's 24 December it misses 8 planes and
counts 12 other things, and lands 4 over. The size cut on the published detector's boxes
reached 38 (see [a size for each detection](#a-size-for-each-detection)).

Why it misses more was looked at after the test, so it is a reading and no test. At 33
missed planes the two scores were read at the plane. At 9 the first output says aircraft
and the second says small. At 13 the first output itself is under a half: teaching it
every aircraft did not lift it at Denver's regional jets. At 11 both are over a half and
their product is under the threshold of 0.545: two scores of 0.7 make 0.49. A product asks
both steps to be sure at once, and near 26 m neither is.

What this doesn't show:

- **That two steps can't work.** One way of joining them failed. A size step that only
  takes aircraft out when it is sure they are small was not tried, and trying it now on
  the same test airports would be fitting to them. It was tried later on
  [seven fresh airports](#seven-fresh-airports-and-a-size-step), and
  [a third set](#a-third-set-and-the-published-detector-stays) closed the question.
- **Which aircraft the 30 detections are on.** The test airports' set-aside labels don't
  say small or near 26 m, except where a day was checked.
- **Sizes by eye that are exact.** My calls of the 455 are good to about 4 m, and
  RarePlanes' length is the fuselage's, where the label rule takes the larger of length and
  wingspan.

### Seven fresh airports and a size step

The eight test airports have been read for several decisions by now, so they can't judge
another idea. Seven more were picked from EarthView's listings alone, before any image was
read: Chicago Midway, Dallas Love Field, Guayaquil, Asunción, Luanda, Kuwait and Bangkok
Don Mueang, each on one day in late 2022. None is among the 30 or in RarePlanes. They were
labeled by eye on the 1 m pictures before any detector ran on them: 170 planes, and 301
aircraft set aside, each with a kind. The labels are one labeler's. A second person
reviewed them in the labeling page after the figures below were made, here and in
[the third set](#a-third-set-and-the-published-detector-stays), and changed none; no blind
second pass has checked them. Before that review the same labeler had looked again at the
marks that the detectors disagreed with in both sets: the nine planes that three or more
of the five detectors missed are planes of 30 m and more, and five aircraft called small that both networks took for large
measure 24 to 28 m and are now called too near to call, two here and three in the third
set. That moves no score, since both kinds are set aside. The figures by kind below are
with those five.

The idea left open above: keep the aircraft score of the every-aircraft network, and drop
a detection only where the size output is sure the aircraft is small. A detection is a peak
of the aircraft output at or over one limit, dropped if the size output there is under a
second. Nothing was retrained: the networks are the two of the study above. Both limits
were set on the validation airports. The score there hardly moves with the second limit,
so the rule was the smallest limit within 0.002 of the best F1, which is 0.10 for both
seeds, with aircraft limits of 0.54 and 0.58.

Four predictions for the first seed were written down before the run, with the rule that
the step is put forward as the next published detector if the first two hold for the first
seed and the first for the second. The seven airports were read once.

| | Planes found of 170 | On no labeled aircraft | On aircraft set aside | Of those, small | Count's distance from the planes |
|---|---|---|---|---|---|
| Published | 165 | 16 | 65 | 36 | 76 |
| Seed 0, size step | 165 | 20 | 45 | 16 | 60 |
| Seed 0, product | 164 | 13 | 31 | 5 | 38 |
| Seed 1, size step | 166 | 15 | 43 | 17 | 54 |
| Seed 1, product | 167 | 14 | 35 | 8 | 46 |

The count is every detection in the scene, and its distance from the planes is summed over
the seven airports. The product is the every-aircraft detector as tested above, at its own
thresholds.

- **The first held.** The step was to find at least as many planes as the published
  detector less 1% of the planes: 165 and 165, and 166 for the second seed.
- **The second held.** Its detections on aircraft set aside were to be at most 75% of the
  published detector's: 45 of 65 is 69%, and 43 is 66%.
- **The third held by one plane, and failed for the second seed.** The step was to miss
  fewer planes than the product of the same network: 5 against 6 for the first seed, 4
  against 3 for the second.
- **The fourth held.** The count's distance from the planes was to be lower than the
  published detector's: 60 and 54 against 76.

So by the rule the size step is put forward. It is not published: that is a decision of
its own, and the same table speaks for the product as well. Nothing predicted it, but on
these airports the product has fewer detections on aircraft set aside than the step, 31
and 35, and a count nearer the planes, 38 and 46, and it finds 164 and 167 planes. On the
first eight airports the product had found 8 planes fewer than the published detector's
614; here it finds one fewer and two more. So the two sets of airports disagree about the
product.

A reading, not a test, since those airports are used up: at the same limits on the first
eight, the step finds 612 and 608 of the 625 planes where the published detector finds 614
and the product 606, with 37 and 34 detections on aircraft set aside against 49 and against
the product's 30 and 27.

What neither removes is the aircraft too near 26 m to call. Of the published detector's 65
detections on aircraft set aside, 26 are on those; the step has 26 and 23 there and the
product 24 and 25. What falls is the detections on small aircraft, from 34 to 14 and 15
with the step and to 3 and 6 with the product. At Midway, with its business jets, the
published detector counts 37 where 19 planes stand, the first seed's step 25 and its
product 19.

Each detection on no label and each missed plane was looked at once after the run. Seven
of the 26 places with such a detection were aircraft in parts of Don Mueang that the
labeling had left out, a south apron of twin props, a museum and two yards, and one was an
aircraft on display beside a road at Guayaquil. Those places were then labeled whole, with
26 marks, 2 of them planes. No label written before the run was changed. The others are
jet bridges at Don Mueang, trucks on lots at Midway, and roofs. With the added marks:

| | Planes found of 172 | On no labeled aircraft | On aircraft set aside | Count's distance from the planes |
|---|---|---|---|---|
| Published | 166 | 6 | 74 | 74 |
| Seed 0, size step | 167 | 11 | 52 | 58 |
| Seed 0, product | 166 | 7 | 35 | 36 |
| Seed 1, size step | 168 | 8 | 48 | 52 |
| Seed 1, product | 169 | 7 | 40 | 44 |

The four predictions read the same on it.

What this doesn't show:

- **That the step is the better of the two.** By planes found it is within 1% of the
  published detector on both sets of airports, and the product is not on the first. By
  everything else here the product is ahead. Fifteen airports don't settle a difference of
  a few planes.
- **Labels a second person checked.** The seven airports are labeled by the same eye that
  called the kinds at the training airports, and the planes that eye and all five runs
  missed are in no count.
- **Other days.** Each airport is one day. The first eight were checked on more days, and
  the product missed most on some of those.

### A third set, and the published detector stays

The two sets of airports disagreed about the product, so a third was to decide which of
the two takes the published detector's place, if either. More days at the seven airports
were not to be had: only Don Mueang has a second day that covers it. So the set is the
airports of the same listings that were never read: Omaha on one day, Houston Hobby on
one, and Bahrain on three days from July to November 2022. Don Mueang's second day was in
the plan and was dropped by the plan's own rule, before any label: thin cloud lies over its
aprons. That leaves five scenes of three airports, labeled by eye on the 1 m pictures before
any detector ran on them: 104 planes and 101 aircraft set aside. Nothing was trained or set
again. The networks and limits are those above.

The rule was written down first. A candidate passes if the first seed finds at least as
many planes as the published detector less 1% of the planes, if its detections on aircraft
set aside are at most 75% of the published detector's, and if the second seed finds that
many planes too. If neither passes, the published detector stays and the question is
closed. The five scenes were read once.

| | Planes found of 104 | On no labeled aircraft | On aircraft set aside | Of those, small | Count's distance from the planes |
|---|---|---|---|---|---|
| Published | 100 | 3 | 47 | 30 | 46 |
| Seed 0, size step | 100 | 6 | 19 | 6 | 21 |
| Seed 0, product | 100 | 5 | 15 | 2 | 16 |
| Seed 1, size step | 98 | 5 | 17 | 7 | 20 |
| Seed 1, product | 98 | 6 | 11 | 1 | 15 |

**Neither passes, each by one plane.** The first seed of both finds 100 planes, as the
published detector does, with 19 and 15 detections on aircraft set aside against 47. The
second seed of both finds 98, and 99 were asked. So the published detector stays.

Six predictions were written down with the rule. Three held: both candidates cut the
detections on aircraft set aside far enough, and the product has fewer of them than the
step for both seeds. Three failed: the step and the product were each to find enough
planes with both seeds, and no candidate was to be further from the labeled planes than the
published detector on any of Bahrain's three days. On 25 September the published detector
counts 36 where 33 planes are labeled, and the candidates 37 and 38.

The three sets beside each other, on the labels written before each run:

| | Planes | Published | Seed 0, size step | Seed 0, product | Seed 1, size step | Seed 1, product |
|---|---|---|---|---|---|---|
| First eight, planes found | 625 | 614 | 612 | 606 | 608 | 606 |
| Seven fresh, planes found | 170 | 165 | 165 | 164 | 166 | 167 |
| Third set, planes found | 104 | 100 | 100 | 100 | 98 | 98 |
| First eight, on aircraft set aside | | 49 | 37 | 30 | 34 | 27 |
| Seven fresh, on aircraft set aside | | 65 | 45 | 31 | 43 | 35 |
| Third set, on aircraft set aside | | 47 | 19 | 15 | 17 | 11 |

The first eight were read at these limits after they were used up, so their line is a
reading. Over all three sets both candidates have fewer detections on aircraft set aside
than the published detector, every time. Neither finds as many planes as it on all three
with both seeds: each loses planes on at least one set, 2 to 8 on its worst. That is the
published detector's case. It counts business jets as planes, 45 detections at Houston
Hobby where 15 planes stand against 19 to 24 for the candidates, and it misses the fewest
planes of 26 m and more.

Each detection on no label and each missed plane was looked at once after the run. Two of
the 11 places with such a detection are planes waiting at the end of Bahrain's runway on
25 September, which the labeling had read at low magnification only. They were added, and
that place was read on all three days. The other nine are a reef, a car park, houses, a
road crossing and ice on a river at Omaha. With the two added planes the published
detector and the first seed find 102 of 106 and the second seed 100, where 101 were asked,
so the verdict is the same.

What this doesn't show:

- **That the candidates are worse.** They fail a rule that asks both seeds to keep every
  plane but one, on a set where one plane is 1%. The second seed's lost planes are at
  Bahrain, five of them on 16 November, a softer picture on which the published detector
  misses three as well.
- **Three airports' worth.** 86 of the 104 planes are Bahrain's, on three days of one
  airport with many of the same aircraft at the same stands. Omaha has 3 planes.
- **Labels made twice.** As for the seven, one labeler made them, and the second person's
  review changed none. No blind second pass was made.
- **What retraining would do.** Both candidates are the two networks of one study at fixed
  limits. A network trained again with what these sets taught is another question, and
  these 18 airports can no longer judge it.

## Architecture

```
 Python (training)                                  Rust (inference)
 ─────────────────                                  ────────────────
 download tiles ─► split by scene ─► fine-tune ─►   planes.onnx + planes.json ─► classify tiles
 (Kaggle)          (train/val/test)   ResNet-18     ships.onnx  + ships.json  ─► scan scenes
```

Python and Rust share one contract: an ONNX file with the network and its preprocessing,
and a JSON file that says how to use it. On CPU, Rust reproduces the Python scores exactly,
checked tile by tile across both datasets.

Each model answers one yes/no question, at the tile size of its dataset:

| Model  | Question                    | Tile size | Training data                                                                                |
| ------ | --------------------------- | --------- | -------------------------------------------------------------------------------------------- |
| planes | Does this tile show a plane? | 20×20 px  | [PlanesNet](https://www.kaggle.com/datasets/rhammell/planesnet), 32,000 tiles                 |
| ships  | Does this tile show a ship?  | 80×80 px  | [ShipsNet](https://www.kaggle.com/datasets/rhammell/ships-in-satellite-imagery), 4,000 tiles |

Both datasets come from 3 m per pixel Planet imagery of California.

The detectors, for planes at airports and for ships in radar and Sentinel-2 scenes, use the
same contract with another kind of network: it sees a scene in large tiles and marks where
each object's center is and how large it is.

| Area      | Implementation                                                    |
| --------- | ----------------------------------------------------------------- |
| Training  | Python 3.11+, PyTorch, torchvision, ONNX, ONNX Runtime            |
| Inference | Rust (2024 edition), `ort`, `image`, `clap`                       |
| Web demo  | A static page with ONNX Runtime Web                               |
| Tooling   | uv, ruff, pytest, rustfmt, clippy, GitHub Actions                 |

## Install

Each [release](https://github.com/stefanlojka/groundtruth/releases) has the command-line
tool for macOS (Apple silicon), Linux (x86_64 and ARM) and Windows (x86_64), and the
trained models. Unpack the tool and the models side by side:

```sh
groundtruth scan -m models/planes.onnx airport.png --annotate planes.png
groundtruth planes -m models/plane_detector.onnx airport.png --annotate planes.png  # from 0.5.0
```

The macOS binary is not signed. If macOS refuses to open it, run
`xattr -d com.apple.quarantine groundtruth` once. The Linux binaries need glibc 2.38 and
GCC 14's libstdc++, as in Ubuntu 24.04 and Debian 13 or newer. To build from source
instead, see below.

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/) and Rust 1.92 or newer. uv installs
Python 3.14 and the Python dependencies on first use.

```sh
# Train and export (Python)
uv run gt-train download all     # fetch both datasets into data/ (about 290 MB)
uv run gt-train train all        # fine-tune; writes models/planes.pt and models/ships.pt
uv run gt-train export all       # write models/*.onnx and models/*.json

# Run inference (Rust)
cargo build --release
./target/release/groundtruth info models/planes.onnx
./target/release/groundtruth classify -m models/ships.onnx data/ships/tiles
./target/release/groundtruth scan -m models/planes.onnx data/planes/scenes/scene_1.png \
    --device fast --annotate planes.png
```

## Usage

### Command line

`classify` gives one verdict per tile. Arguments can be image files or directories.

```
$ groundtruth classify -m models/ships.onnx tile_a.png tile_b.png
no-ship  0.000  tile_a.png
ship     1.000  tile_b.png
2 tiles: 1 ship, 1 no-ship
```

`scan` slides the model's tile across a scene and keeps every window that scores at or
above the decision threshold. It then merges overlapping windows (non-maximum suppression),
so each object is reported once. Give `--model` more than once to look for several kinds of
object in one run.

```
$ groundtruth scan -m models/ships.onnx data/ships/scenes/sfbay_1.png --device fast
ships: 9 found in 4.4s
label       x       y  size  score
ship     2460    1260    80  1.000
ship     2180     460    80  0.999
...
```

| Option            | Purpose                                                           |
| ----------------- | ----------------------------------------------------------------- |
| `--stride N`      | Pixels between windows (default: a quarter of the tile size)      |
| `--threshold T`   | Minimum score for a detection (default: stored with the model)    |
| `--iou F`         | Overlap above which two detections are merged (default: 0.2)      |
| `--device D`      | `cpu` (default) or `fast`; see [performance](#performance)        |
| `--annotate FILE` | Save the scene with a frame drawn around each detection           |
| `--geojson FILE`  | Save the detections as GeoJSON boxes, for a GeoTIFF scene         |
| `--json`          | Print machine-readable output, with the scan's provenance         |

A scene can be a GeoTIFF, such as a Planet visual product (8-bit colour; 16-bit analytic
products are refused). `scan` then also reports the longitude and latitude of each
detection's centre, and `--geojson` saves the boxes for GIS tools. Coordinates are
converted from WGS 84, its UTM zones and Web Mercator; other projections give pixel
positions only. On GDAL-written GeoTIFFs of an airport scene, the coordinates agree with
GDAL and PROJ to within a millimetre. A warning goes to stderr when a GeoTIFF's pixels are
smaller than 2 m or larger than 4.5 m on the ground, since the models were trained on 3 m.

The `--json` output and the `--geojson` file record how the scan was made, under
`provenance`: the SHA-256 checksums of the scene, each model and its description, the
threshold and stride each model used, the other settings, the program's version and the
time. Files are recorded by the path they were given. `verify` checks a report against
the files and repeats the scan: it fails if a file has changed, or if the scan finds other
detections or scores that differ by more than `--score-tolerance` (default 0.0001). On the
CPU, scores repeat exactly on the same machine.

```
$ groundtruth scan -m models/ships.onnx data/ships/scenes/lb_4.png --json > lb_4.json
$ groundtruth verify lb_4.json
report lb_4.json by groundtruth 0.2.0, 2026-12-20T18:59:46Z
scene  same      sha256 a8da4348…  data/ships/scenes/lb_4.png
model  same      sha256 4b0ea03a…  models/ships.onnx
model  same      sha256 b0f280c1…  models/ships.json
detections: 3 of 3 found again, scores within 0.00e0
verified
```

`--scene` and `--model` point `verify` at files that have moved since the scan.

The plane and ship models in the web demo, and in releases from 0.5.0, are the same networks
as before, saved again without the notes the exporter left in them, which named files of the
computer they were exported on. Their checksums differ from the earlier files', so `verify`
reports the model as different for a report made with those, though a scan finds the same.

`planes` finds the planes in a scene of an airport with the [plane
detector](#trained-on-22-more-airports). Where `scan` reports windows of one size, it gives
each plane's center and the width and height of its box, and keeps planes parked side by side
apart. The scene is an 8-bit color image with pixels of about 3 m, as for `scan`.

```
$ groundtruth planes -m models/plane_detector.onnx data/earthview/3m/test/DXB_20221203.png
planes: 102 found in 3.6s
       x         y  width  height  score
  1163.2    1274.7   21.8    19.4  0.979
   961.0    1112.7   20.7    22.3  0.961
...
```

`--threshold`, `--device`, `--annotate`, `--geojson` (each plane's box) and `--json` work as
for `scan`, with longitude and latitude for a GeoTIFF. `verify` repeats these reports too: it
fails unless it finds each plane within half a pixel of where the report has it, with the
same score and a box within a pixel. This scene of Dubai's airport, 1,667 × 1,667 pixels or
5 × 5 km, takes 3.6 seconds on an M1 Pro's CPU and 1.8 with `--device fast`. Of its 102
detections, 97 are its 97 labeled planes and 5 are at small aircraft, which the labels set
aside.

The detector was measured on images shrunk to 3 m from sharper ones. In PlanetScope images,
which are softer, [the classifier finds more planes](#whole-airport-scenes). The command is
in the tool from version 0.5.0; `gt-train export-detector`
[below](#repository-layout) writes the model from a trained one.

`radar` finds ships in a Sentinel-1 radar scene with the [radar ship
detector](#ships-in-radar-scenes), at least 200 m from land. The scene is a folder with
`VV_dB.tif` and `VH_dB.tif`, the backscatter in dB, and `water.tif`, 0 on land, all on one
grid of 10 m pixels; `scripts/sentinel1_ais.py scene` makes one from a scene's name and a
bounding box.

```
$ groundtruth radar -m models/radar/ships.onnx data/sentinel1/<scene> --history data/sentinel1/*/
radar ships: 72 found in 20.3s
22 left out: their spots were bright in earlier scenes (12 used)
        x          y  length  score         lon         lat
   2359.3     1929.2   127 m  0.898   10.970994   55.938303
   1698.7     6406.8   100 m  0.885   10.846209   55.537837
...
```

With `--history`, detections at spots that were already bright on earlier days, such as
buoys and turbines, are left out; so is a ship at anchor since. It compares only with scenes
of the same place from earlier days, and needs at least two. `--threshold`, `--device`,
`--geojson` (points) and `--json` work as for `scan`; the JSON report also lists what was
left out. A scene of 6,000 × 7,000 pixels takes about 20 seconds on an M1 Pro and 2 GB of
memory. Releases include the trained radar model from version 0.3.0; the commands
[below](#ships-in-radar-scenes) train and export one.

From version 0.4.1, `verify` repeats these reports too. It checks the scene's three files and
the model against the report's checksums, searches again, and fails unless it finds each ship
within half a pixel of where the report has it, with the same score and a length within 1 m.
For a report made with `--history` it also checks the earlier scenes the report names, which
are those that showed at least one detection's spot, and repeats the comparison: what each
spot showed on earlier days, and which detections that left out. `verify --history` points
it at earlier scenes that have moved.

The model's threshold of 0.2 was set in Danish waters. Elsewhere, `--threshold 0.55`
[leaves far fewer false detections](#a-threshold-for-other-seas), but also finds fewer ships.

`optical` finds ships in a Sentinel-2 image with the [Sentinel-2 ship
detector](#ships-in-sentinel-2-images), under a clear sky and at least 200 m from land. The
scene is a folder with `image.tif`, the bands B02, B03, B04 and B08 as 16-bit numbers,
`clear.tif`, 0 under clouds, and `water.tif`, 0 on land, on one grid of 10 m pixels;
`scripts/sentinel2_ais.py scene` makes one from a day and a bounding box.

```
$ groundtruth optical -m models/sentinel2/ships.onnx data/sentinel2/<scene> --device fast
optical ships: 53 found in 13.0s
        x          y  length  score         lon         lat
   1703.3     3651.1   137 m  0.664   13.857772   55.174624
   1195.1     3594.4   108 m  0.661   13.777850   55.178946
...
```

`--threshold`, `--device`, `--geojson` and `--json` work as for `radar`, and `verify` repeats
these reports the same way; there is no `--history`. A scene of about 6,000 × 7,000 pixels
takes under 30 seconds on an M1 Pro's CPU and 1.5 GB of memory. On four such scenes it
found the same ships as the Python code the network was measured with, scores within 0.0005,
but for one that scored 0.3001 at a threshold of 0.3. Releases include the trained model from
version 0.4.0; the commands [below](#ships-in-sentinel-2-images) train and export one.
`-m models/sentinel2/ships_8bit.onnx` runs [its 8-bit version](#on-one-processor-core), a
quarter the size and about twice as fast on a whole scene.

### Web demo

`demo/` is a static page, published as a
[Hugging Face Space](https://huggingface.co/spaces/stefanlojka/groundtruth). Everything
runs in the browser:

- The example scenes come with the score of every window, computed when the Space is built.
  They open instantly and download no model, and the threshold and overlap sliders re-run
  detection straight away. The Dubai example comes with the plane detector's results instead,
  down to a score of 0.05.
- An uploaded image is scored with ONNX Runtime Web, on the GPU where the browser supports
  WebGPU and otherwise on the CPU. On an Apple M1 Pro the GPU is 20 to 25 times faster, with
  the same detections on the example scenes. The model (about 43 MB) downloads on the first
  scan.
- The plane detector is a third choice for an uploaded image. Its model is 11 MB. In Chrome
  on an M1 Pro it searched the Dubai scene's 16 tiles in 1.7 s on the GPU and 26 s on the
  CPU, and found the same 102 planes as the CLI both times, with the same positions and
  scores to the digits the page shows.
- An uploaded GeoTIFF is read with [geotiff.js](https://geotiffjs.github.io), and its
  detections get longitude and latitude and can be saved as GeoJSON, as with the CLI.
  `demo/geo.js` follows the Rust georeferencing, with the same projections and pixel-size
  warning; the tests check it against PROJ, and the page against the CLI.
- The San Francisco airport and Bay examples show coordinates too. They are plain PNGs, but
  some dataset tiles were cut from them, and each tile's file name gives the longitude and
  latitude of its centre. The Space builder fits a georeference to those tiles (66 and 18),
  which places every one within a pixel. The Dubai example has its EarthView scene's own.

`demo/detect.js` follows the Rust detection step, for the classifiers' windows and for the
detector's tiles and peaks. The tests check it against `demo/scanner.py`, a NumPy port of
both, and check that against the Rust CLI.

```sh
uv run python scripts/build_space.py     # build dist/space: page, models, scored examples
python3 -m http.server -d dist/space     # then open http://localhost:8000
hf upload <user>/<space> dist/space . --repo-type space --exclude .groundtruth-space
```

### Library

```rust
use groundtruth::{Classifier, Device, PlaneDetector, ScanOptions};

let mut ships = Classifier::load_on("models/ships.onnx", Device::Accelerated)?;
let scene = image::open("harbor.png")?.to_rgb8();
for hit in ships.scan(&scene, &ScanOptions::default())? {
    println!("{} at ({}, {}), score {:.2}", hit.label, hit.x, hit.y, hit.score);
}

// The plane detector gives each plane's center and box; `None` is the model's own threshold.
let mut detector = PlaneDetector::load_on("models/plane_detector.onnx", Device::Cpu)?;
let airport = image::open("airport.png")?.to_rgb8();
for plane in detector.detect(&airport, None)? {
    println!("plane at ({:.0}, {:.0}), {:.0} x {:.0} px", plane.x, plane.y, plane.width, plane.height);
}
```

## Performance

Scan times on an Apple M1 Pro:

| Scene                          | Windows | `--device cpu` | `--device fast` |
| ------------------------------ | ------- | -------------- | --------------- |
| `sfbay_1.png`, ships model     | 11,954  | 45 s           | 4 s             |
| `scene_1.png`, planes model    | 54,450  | 189 s          | 15 s            |

- **`cpu`** (default) computes in full 32-bit precision. Its scores are identical to the
  ones Python computed at export, so the results table applies exactly.
- **`fast`** hands the model to Apple's CoreML. It's roughly ten times faster but computes
  at lower precision: scores of borderline tiles shift by up to 0.03. Across all 36,000
  dataset tiles, this changed 3 verdicts, all in the planes dataset.

### On one processor core

A step toward low-power hardware: how fast the detectors run on a single core without a
GPU, and whether the detectors can compute in 8 bits. `scripts/small_models.py time`
runs one tile, as the commands cut scenes into them, in ONNX Runtime with one thread.

| Detector                 | File    | One tile covers | Performance core | Efficiency core |
| ------------------------ | ------- | --------------- | ---------------- | --------------- |
| Plane detector           | 11.4 MB | 1.8 km² at 3 m  | 0.86 s           | 5.5 s           |
| Plane detector, 8-bit    | 2.9 MB  | 1.8 km² at 3 m  | 0.25 s           | 1.5 s           |
| Radar ship detector      | 2.7 MB  | 105 km² at 10 m | 1.9 s            | 12.6 s          |
| Sentinel-2 ship detector | 2.7 MB  | 105 km² at 10 m | 1.9 s            | 14.2 s          |
| Sentinel-2 ship, 8-bit   | 0.7 MB  | 105 km² at 10 m | 0.62 s           | 4.5 s           |

The cores are an Apple M1 Pro's. The efficiency column is the same run under `taskpolicy -b`,
which keeps a program on the efficiency cores at low priority. The computer was in use, and
repeated runs differed by up to a quarter. An airport scene of 5 × 5 km is 16 tiles: 14 s on
one performance core, and 4 s in 8 bits. A ship detector covers about 55 km² of sea a second,
and the 8-bit Sentinel-2 one about 170. Its row was timed later with the computer busier: on
the efficiency core three runs took 3.9 to 5.3 s, and the 32-bit detector 10 to 16 s beside them.

`scripts/small_models.py shrink` makes the 8-bit plane detector. The convolutions, the
additions between them and the pooling compute in 8 bits. The upscaling and color
normalization before them stay in 32 bits, and so does the last layer: with only 256
possible scores, neighboring cells would tie and one plane would be marked twice. 324 crops
of the 169 training scenes show it the range of the numbers in each layer, and the 40
held-back scenes pick its threshold by the rule that picked the first one's.

|        | Threshold | Held-back scenes (1,110 planes) | Eight test airports (625) | RarePlanes test scenes (1,677) |
| ------ | --------- | ------------------------------- | ------------------------- | ------------------------------ |
| 32-bit | 0.526     | 1,047 found, 18 other, AP 0.978 | 614 found, 5 other, AP 0.997 | 1,596 found, 69 other, AP 0.980 |
| 8-bit  | 0.552     | 1,042 found, 11 other, AP 0.978 | 607 found, 5 other, AP 0.997 | 1,583 found, 44 other, AP 0.981 |

Average precision is the same in all three sets, so the 8-bit detector ranks its detections
as well. Its threshold comes out higher, and at it it finds 7 planes fewer at the test
airports, and in RarePlanes 13 planes fewer with 25 fewer other detections.

`groundtruth planes -m models/plane_detector_8bit.onnx` runs it as it is. On the Haneda
test scene the Rust tool and the Python code find the same 110 detections, `groundtruth
verify` repeats them, and the search takes 2.4 s on all cores where the 32-bit one takes 6.3 s.

`scripts/small_models.py shrink-ships` does the same for a ship detector. Their scenes were
no longer on disk, so six training windows and the validation windows of each detector were
read again from the Planetary Computer: the same products, and in all 19 windows the same
reporting ships and open sea as in the labels kept from training, once each window has its
water mask of that time (since then, sea beyond the land-cover map's edge counts as sea).
24 tiles of the six training windows, half around a labeled ship and half on the open sea,
show the network the range of its numbers, and the validation windows pick the threshold
by the rule that picked the first one's. What an 8-bit detector has to do to be offered was
written down before an image was read: at its own threshold find at most 3% fewer reporting
ships, and at 10, 20, 40 and 80 detections without a reporting ship per 1,000 km² find
within 3% of the 32-bit number.

|                    | Threshold | Reporting ships found | Without a ship, per 1,000 km² | Found at 10, 20, 40, 80 per 1,000 km² |
| ------------------ | --------- | --------------------- | ----------------------------- | ------------------------------------- |
| Sentinel-2, 32-bit | 0.30      | 84 of 93              | 26.7                          | 75.6, 83.0, 86.0, 87.0                |
| Sentinel-2, 8-bit  | 0.30      | 84 of 93              | 25.8                          | 75.0, 83.0, 86.0, 87.0                |
| Radar, 32-bit      | 0.20      | 62 of 72              | 9.2                           | 62.0, 63.4, 64.6, 65.0                |
| Radar, 8-bit       | 0.25      | 62 of 72              | 9.4                           | 62.0, 62.0, 62.5, 65.0                |

The numbers at a rate are interpolated between thresholds. The Sentinel-2 detector does
both. The radar detector fails the second: at 40 per 1,000 km² it finds 3.2% fewer ships,
about two of the 72, so no 8-bit radar detector is offered. At their own thresholds both
8-bit detectors find as many ships in each length class as the 32-bit ones.

A second try at the radar detector changed one thing, the tiles that show the network its
ranges: 48 of them, from six training windows not used the first time, read again (2.6 GB).
The two conditions were written down again for the first draw of tiles, and with them that
a file is offered only if that draw meets both and at least four of five draws do. The
first draw fails the second condition again, with 4.0% fewer ships at 40 per 1,000 km². The
other four meet both, with 2.5 to 2.9% fewer there. So still no 8-bit radar detector is
offered. Every draw finds 62 of the 72 at its own threshold, with 9.1 to 9.9 detections
without a ship per 1,000 km², and at 20, 40 and 80 per 1,000 km² each finds 0.7 to 4.0%
fewer ships than the 32-bit detector and none finds more. The loss is one to three ships of
72 whatever tiles are shown, and which side of 3% it falls on is the draw.

For days its threshold wasn't picked on, the Rust tool searched the nine San Pedro Bay days
that have kept ship reports with the 8-bit Sentinel-2 detector, as the series is searched.
The count of large ships is the same on seven days and one apart on two (270 and 270 in
all), both detectors count 224 of the 245 reporting ships of 100 m and more, and the count
of long ships is the same on all nine days. The two predictions written down for these days
held. `groundtruth optical -m models/sentinel2/ships_8bit.onnx` finds the 84 of 93 in the
validation windows too, `groundtruth verify` repeats its search, and a whole window takes
18 s on all cores where the 32-bit detector takes 36 s. Between the Rust tool and the Python
code the 8-bit scores differ by up to 0.02 at the same place, where the 32-bit ones differ
by 0.0004, so a detection near the threshold can fall on either side: 176 against 174 in
one window. Probably the rounding to 8 bits enlarges the small difference between the two
programs' inputs; that is not tested.

What this doesn't show:

- **A low-power computer.** Nothing was run on one, and no power was measured: these are
  two kinds of core of a laptop.
- **The ship detectors' test windows.** The 8-bit Sentinel-2 detector is compared on the
  validation windows, which also pick its threshold, and at one port. No test window was
  read, and six of the 23 training windows showed it its ranges.
- **Other processors.** 8-bit arithmetic can differ between kinds of processor. These numbers
  are from an ARM processor; on others the scores may differ, which is not checked, and then
  `verify` would not repeat an 8-bit search made elsewhere.
- **A first look.** Which layers compute in 8 bits was chosen between two variants on the
  held-back scenes, but an earlier trial of both was also run on the test airports (608 and
  614 found, at the 32-bit threshold).

The 8-bit Sentinel-2 ship detector is with the models in the Space, and releases from
0.6.1 include it; the web demo doesn't use it. The 8-bit plane detector is in neither. In
the browser it is no faster: on
one thread of ONNX Runtime Web's WebAssembly, which the demo uses where there is no WebGPU,
a tile of the Haneda test scene took 1.7 s with the 8-bit model and 1.6 s with the 32-bit one
(Chrome on the same M1 Pro, three runs each). Both found the same 110 planes there as in
Python, with scores within 3e-7. On WebGPU it was not tried.

```sh
uv run python scripts/small_models.py shrink models/plane_detector.onnx    # models/plane_detector_8bit.onnx
uv run python scripts/evaluate_scenes.py --onnx models/plane_detector_8bit.onnx --scenes data/earthview/3m
uv run --group sentinel1 python scripts/small_models.py shrink-ships models/sentinel2/ships.onnx \
    --train data/sentinel2/train --val data/sentinel2/val    # models/sentinel2/ships_8bit.onnx
uv run python scripts/small_models.py time models/plane_detector.onnx models/plane_detector_8bit.onnx \
    models/radar/ships.onnx models/sentinel2/ships.onnx
```

## Engineering decisions

- **Split by scene.** Tiles cut from the same satellite pass are near-duplicates. A random
  split by tile would put them in both training and test data and inflate the metrics, so
  each scene goes wholly to train (70%), validation (15%) or test (15%), by a stable hash
  of its identifier.
- **Preprocessing inside the model.** Upscaling and ImageNet normalization are part of the
  exported ONNX graph. The Rust side only crops pixels and scales them to 0–1, so training
  and serving preprocessing can't drift apart.
- **Threshold stored with the model.** The threshold is chosen on validation data to
  maximize F1, fixed before the test evaluation, and written to the JSON file along with
  the tile size and labels.
- **Checked export.** `gt-train export` runs the ONNX file through ONNX Runtime and fails
  if its output differs from PyTorch by more than 1e-4. The exported models match to
  within 1e-6.
- **Explicit device.** By default, the `ort` crate picks a hardware accelerator, which
  quietly changes model outputs. groundtruth always sets the device, and defaults to the
  reproducible one.

## Testing and quality

| Suite  | Scope                                                                                    |
| ------ | ---------------------------------------------------------------------------------------- |
| Python | 306 tests: data parsing and splitting, finding tiles in scenes, pairing detections with labeled planes in whole scenes, joining EarthView tiles into airport scenes, the hand-labeling page, the builder of the airports dataset, counting planes over days on shared ground, counting large ships over the clear days of years and over radar passes, the 8-bit plane and ship detectors and the timing of a tile, the plane and radar detectors' training targets and tiled inference, the plane detector's export, the radar labels and fixed objects, pairing detections with reporting ships, bright spots in Sentinel-2 images, the Sentinel-2 detector's labels, input and baseline, the check that a sea's position reports are complete, georeferencing the example scenes from them, xView3 scoring of saved detections, metrics, model, CLI, parity between languages (model scores; what the plane detector finds; what the Sentinel-2 detector sees; the web demo's detection and its plane detector against the Python scanner and the Rust CLI), the web demo's map projections against PROJ, the web demo's page in Google Chrome on the GPU and the CPU (including the plane detector, GeoTIFF uploads and phone-sized screens), and a full train-and-export run on a synthetic dataset |
| Rust   | 70 tests: window geometry, non-maximum suppression, a detector's peaks, frames drawn at a scene's edges, metadata and shape validation, GeoTIFF georeferencing and map projections (against PROJ), the radar scenes' open sea and earlier days, the Sentinel-2 images' clear sea and its brightness, CLI end to end, planes found with their boxes, repeating scans and searches for planes and ships from their reports, and inference through ONNX Runtime |

The Rust integration tests and the web demo's page tests use tiny ONNX models that score a
tile by its mean brightness, a radar scene by its brightest pixels or an airport by its
reddest, so they need no trained weights or downloaded data.
The page tests run the installed Google Chrome through Playwright and are skipped without
it.

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check .
cargo test
cargo clippy --all-targets -- -D warnings && cargo fmt --all --check
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the same checks on every
push and pull request.

## Known limitations

- **Some sample scenes were used in training.** Matching every tile of the datasets pixel
  for pixel against the scenes bundled with them (`scripts/scene_sources.py`) shows that `scene_3.png` and `sfbay_1.png`
  to `sfbay_3.png` supplied training tiles, and `sfbay_4.png` validation tiles, so scans of
  them aren't evidence that the models generalize. `scene_1.png` and `scene_2.png` supplied
  only test tiles, and `scene_4.png` and `lb_1.png` to `lb_4.png` contain no tile at all. On
  those last five, checked by eye, 2 of the ships model's 27 detections are false (warehouse
  roofs), and at most 6 of the planes model's 173.
- **Narrow domain.** The models were trained on 3 m per pixel imagery of airports and
  harbors in California. Other resolutions, sensors or regions need retraining.
- **A classifier, not a detector.** A sliding window over a yes/no classifier gives
  fixed-size boxes and one class per model. Ships moored along a quay are often missed,
  because most ships in the training data are in open water, and so are planes parked
  side by side at a gate (see [whole airport scenes](#whole-airport-scenes)).

Next steps are in the [roadmap](docs/roadmap.md): ships in free Sentinel-1 radar and
Sentinel-2 optical images, then planes at 30 airports in Satellogic's free EarthView images,
then running in the Copernicus Data Space Ecosystem, and verifiable reports for open source
investigators. Plane detection in PlanetScope scenes is on hold until there is imagery to
train and test on.

Hard-negative mining, retraining on false positives collected from full-scene scans, is
not on the list: on the scenes held out of training, false positives are rare, and too few
to show that retraining reduced them.

## Repository layout

```
python/groundtruth/     training package: data, model, train, metrics, export, cli;
                        plane detector; radar ship detector
tests/                  Python test suite
crates/groundtruth/     Rust library: model loading, tile classification, scene scanning,
                        planes at airports, ships in radar scenes and Sentinel-2 images
crates/groundtruth-cli/ the `groundtruth` command-line tool
demo/                   static web demo for Hugging Face Spaces (ONNX Runtime Web)
scripts/                ONNX test fixture generator; Space builder for the demo; scene sources;
                        RarePlanes download, whole-scene evaluation, Planet pseudo-labels;
                        PlanetScope import, EarthView airport scenes, hand-labeling page,
                        plane counts over days, 8-bit detectors and timing;
                        xView3 scoring and baseline;
                        Sentinel-1 detections compared with AIS, radar ship detector;
                        Sentinel-2 images compared with AIS, Sentinel-2 ship detector
docs/                   roadmap; images used in this README
data/, models/, dist/   datasets, trained models and the built Space (not tracked in git)
```

`gt-train train` also takes `--arch mobilenet_v3_small` for a lighter network, plus
`--epochs`, `--seed` and learning-rate options (`uv run gt-train train --help`).

The whole-scene evaluation needs the RarePlanes scenes, and GDAL (through rasterio, in
the `rareplanes` dependency group) to shrink them:

```sh
uv run --group rareplanes python scripts/rareplanes.py fetch     # 3.9 GB into data/rareplanes
uv run --group rareplanes python scripts/rareplanes.py prepare
uv run python scripts/evaluate_scenes.py --classifier models
uv run gt-train train-detector            # writes models/plane_detector.pt
uv run python scripts/evaluate_scenes.py --detector models/plane_detector.pt
uv run python scripts/evaluate_scenes.py --detector models/plane_detector.pt --planesnet data
```

To train it on PlanetScope scenes as well, label planes in them with the two models, then
train again (this overwrites `models/plane_detector.pt`):

```sh
uv run python scripts/planet_labels.py data/planes/scenes/scene_4.png data/ships/scenes/*.png
uv run gt-train train-detector --planet-share 0.2
```

PlanetScope scenes of airports (see the [roadmap](docs/roadmap.md)) go in the same way,
clipped to 5 × 5 km around each airport and split by airport; a page on this computer then
shows each scene with its labels to check and correct by hand:

```sh
uv run --group rareplanes python scripts/planet_import.py downloads/*_Visual*.tif
uv run python scripts/label_scenes.py                 # opens http://127.0.0.1:8765/
```

The roadmap's 30 airports in Satellogic's free
[EarthView](https://registry.opendata.aws/satellogic-earthview/) images (1 m, CC BY 4.0) are
made into the same kind of scene. A capture comes as some 180 tiles of 384 m, about 200 MB:

```sh
uv run --group rareplanes python scripts/earthview.py captures DEN            # days, coverage
uv run --group rareplanes python scripts/earthview.py fetch DEN 2022-11-09    # data/earthview/raw
uv run --group rareplanes python scripts/earthview.py prepare DEN 2022-11-09  # data/earthview/3m
uv run python scripts/label_scenes.py data/earthview/3m/test
uv run --group rareplanes python scripts/earthview.py label ATL 2022-11-21    # training scenes only
```

The scene is joined from the unadjusted tiles with one brightness scale for all of it, a
straight line that puts the scene's darkest and brightest half percent where a typical
RarePlanes scene has them; the ready-made pictures brighten each tile on its own. It is
shrunk to 3 m for the detector, and a picture at 1 m is kept beside it, which the labeling
page shows instead, so that planes can be told apart by hand. Scenes start without labels.
`label` has the plane detector mark a training scene, as planes where it is sure and as
doubtful spots down to 30% of its threshold, for the labeling page to correct; it refuses
test scenes, which are labeled by hand alone.

Once the training scenes are corrected, the detector can learn from them along with the
RarePlanes scenes. Whole airports are held back to pick its epoch and threshold, by the
same rule in both sets:

```sh
uv run gt-train train-detector --earthview    # also data/earthview/3m/train
```

`export-detector` writes the trained detector for the command-line tool and the web demo,
and checks the exported network against PyTorch on three sizes of scene:

```sh
uv run gt-train export-detector               # writes models/plane_detector.onnx and .json
./target/release/groundtruth planes -m models/plane_detector.onnx data/earthview/3m/test/DXB_20221203.png
```

The description file credits the datasets the detector learned from. A detector trained
before the trainer recorded them is exported with `--trained-on`, as in
`--trained-on rareplanes planesnet earthview`.

## Ships in radar scenes

For ships in Sentinel-1 radar scenes, `scripts/xview3.py` scores detections on
[xView3](https://iuu.xview.us/) the way xView3 does (its detection F1), and runs a
classical CFAR detector as the baseline to beat:

```sh
uv run --group sentinel1 python scripts/xview3.py baseline data/xview3/validation \
    --labels data/xview3/validation.csv
```

Without labels, ships' own position reports (AIS) measure it too. `scripts/sentinel1_ais.py`
reads a window of a Sentinel-1 scene from Microsoft's Planetary Computer and the water of
the WorldCover land-cover map for the same window, keeps the Danish Maritime Authority's
AIS reports around the satellite's pass, and pairs detections with where each ship was at
that moment, writing both as GeoJSON. A moving ship shows up shifted along the satellite's
track, by over a kilometer for a fast ferry, so each ship is placed where the radar should
show it, from its speed and course.

On ten 60 × 60 km windows of the Kattegat, Skagerrak, Great Belt and Baltic, from morning
and evening passes on five days in December 2026, the baseline found these ships reporting
by AIS on the open sea, at least 200 m from land:

| Ship length | Found |
| ----------- | ----- |
| under 30 m | 21 of 38 |
| 30 to 100 m | 56 of 61 |
| 100 m or more | 159 of 167 |
| length unknown | 0 of 1 |
| all | 236 of 267 (88%) |

Paired detections lay a median 58 m from their ship, 90% within 118 m. Without the shift
correction, 138 of the 267 were found within 200 m, and 220 within 500 m. 309 of 545
detections, 10.6 per 1,000 km² of open sea, had no reporting ship within 200 m: false
alarms, or ships without AIS, such as small boats, which needn't carry it. How many are
which needs a look at each, so this measures recall, and precision only from below: at
least 236 of 545. The scene of 13 December, used to tune the detector, is not among the ten.

Detections and ships are paired so that as many as possible lie within 200 m. Until
21 December 2026 the pairing was xView3's, which makes the total distance of all pairs
least and can leave a ship unpaired although its detection is beside it. Every table on
these windows now uses the new pairing.

```sh
uv run --group sentinel1 python scripts/sentinel1_ais.py scene \
    S1D_IW_GRDH_1SDV_20261201T053203_20261201T053228_005707_00AF78_rtc \
    --bbox 10.6 55.5 11.6 56.1 --name kattegat
uv run --group sentinel1 python -I scripts/sentinel1_ais.py ais data/ais/aisdk-2026-12-01.zip \
    data/sentinel1/S1D_IW_GRDH_1SDV_20261201T053203_20261201T053228_005707_00AF78_rtc_kattegat
uv run --group sentinel1 python scripts/sentinel1_ais.py compare data/sentinel1/*
```

The same reports also train a radar ship detector, with no one labeling a scene
(`scripts/sentinel1_detector.py`, model in `python/groundtruth/radar.py`). Each ship
reporting by AIS is a label where the radar shows it, at the middle of its echo. A CFAR
detection with no reporting ship nearby may be a ship without AIS, so it counts neither way,
unless the same spot is also bright on at least a third of the window's other days: then it
is a fixed object, such as a turbine or a buoy, and no ship. It is a small network trained
from scratch on VV and VH backscatter that marks each ship's center and estimates its length.

It was trained on 27 windows from eight days in November and December 2026, with its
threshold set on three from another day. It was tested on the ten windows above, which also
guided its design, and on six from three more days, which didn't:

| | Found | under 30 m | Unmatched per 1,000 km² | Ship length: score, median error |
| ---------------------- | ---------------- | -------- | ---- | --------- |
| **ten windows** | | | | |
| CFAR, 10 dB | 235 of 267 (88%) | 21 of 38 | 9.7 | 0.74, 15% |
| network | 247 of 267 (93%) | 32 of 38 | 10.7 | 0.86, 10% |
| **six new windows** | | | | |
| CFAR, 10 dB | 87 of 92 (95%) | 13 of 16 | 13.3 | 0.71, 14% |
| network | 88 of 92 (96%) | 14 of 16 | 9.7 | 0.84, 9% |

So the network found more ships than CFAR on the first windows with slightly more unmatched
detections, and one more on the new ones with a quarter fewer. Of three training runs, this
is the one that did best on the validation windows; the three found 245 to 247 and 88 each,
with 10.5 to 10.9 and 9.7 to 11.0 unmatched detections per 1,000 km².

Here CFAR keeps only detections on the open sea of the whole window, as the network does,
and found one ship fewer than above. Its lengths are the size of its bright spot, calibrated
on the training windows; the length scores are xView3's (1 is exact), on the ships of known
length both found: 231 and 85.

An earlier version, trained on each ship's brightest pixel, often marked both ends of a
large ship: on the ten windows, 99 of its detections were second ones within 200 m of a
reporting ship, now 24. Where few unmatched detections are allowed, the new version finds
more ships: 229 to 236 over the three runs against 211, at 100 of them. At 300, it finds 4
to 6 fewer. The network hasn't learned to leave out fixed objects: it has 91 unmatched
detections at them on the ten windows, against CFAR's 97 and the earlier version's 72,
probably because a buoy or a turbine looks much like a ship in a single image.

Earlier images of the same place can help. With `--history`, `evaluate` also leaves out
detections whose spot was bright on at least a third of the earlier days on file, if at
least two earlier days show it:

| | Found | Unmatched per 1,000 km² |
| ---------------------- | ----------------------- | ----------- |
| **ten windows** | | |
| CFAR, 10 dB | 235 → 233 of 267 | 9.7 → 6.0 |
| network | 247 → 245 of 267 | 10.7 → 6.9 |
| **six new windows** | | |
| CFAR, 10 dB | 87 → 86 of 92 | 13.3 → 10.0 |
| network | 88 → 88 of 92 | 9.7 → 7.5 |

A higher threshold also leaves out detections, so the fair question is how many ships are
found at the same number of unmatched ones. Over the three training runs:

| | Unmatched allowed | Found, higher threshold | Found, earlier images |
| --------------- | --- | ---------- | ---------- |
| ten windows | 100 | 229 to 236 | 239 to 241 |
| | 200 | 242 to 244 | 243 to 245 |
| | 300 | 245 to 247 | 248 to 249 |
| six new windows | 50 | 82 to 86 | 85 to 87 |
| | 100 | 87 to 88 | 88 |

So the gain is small, and largest when few unmatched detections are allowed. These windows
don't confirm it: the rule for a fixed object was checked against the ten, and the minimum
of two days was added after one earlier day had cost three ships in the six.

So it was tested once more, on nine windows from three days not used before (18 and
29 November, 12 December 2026), each with its four most recent earlier days, by a rule set
beforehand: in all three training runs, the filter must find more ships than a higher
threshold that leaves as many unmatched detections. It did, by a small margin:

| Of 143 ships | No filter | Filter | Higher threshold, as many unmatched |
| ------------ | --------- | ------ | ----------------------------------- |
| run 1 | 132, 337 unmatched | 129, 178 unmatched | 128 |
| run 2 | 132, 285 unmatched | 129, 139 unmatched | 119 |
| run 3 | 132, 321 unmatched | 129, 160 unmatched | 128 |

The filter halves the unmatched detections, from 10.7 to 12.7 per 1,000 km² to 5.2 to 6.7,
and costs three ships. A higher threshold costs four in two of the runs, so there the gain
is a single ship, which could be chance. The filter gains most at 100 unmatched detections,
5 to 22 ships, and nothing at 300, where it finds up to three fewer. A ship that stays
anchored in one spot for days would be left out too, whether it reports or not.

What are unmatched detections? The earlier version's 309 on the ten windows were judged one
by one from 1 km image crops, and from how bright the same spot is on the other test days:

| Unmatched detection | Count |
| ------------------- | ----- |
| fixed object: bright on another day too (103), or visibly a turbine, breakwater or shore (34) | 137 |
| second detection of a large ship that does report | 105 |
| too faint to call | 50 |
| wake, ghost of a brighter target, or edge of the data | 9 |
| likely small boat or buoy | 5 |
| likely ship without AIS | 3 |

The spots of these detections were bright on 33% of the other days, random sea nearby on
0.5%. So a detection without AIS is seldom an unreported ship: most are fixed objects, or a
reporting ship counted twice. The Great Belt and Bornholm windows have no other test day to
check against. The calls are one reading of 10 m radar images, with nothing to confirm them,
and a ship can lack AIS for ordinary reasons, such as poor reception.

**On xView3.** The network was also measured on the 50 validation scenes of xView3, from
seas around the world, scored by xView3's detection rule on its 15,790 high- and
medium-confidence labels, in 1.38 million km² of water (where xView3's depth map is below
0 m). Nothing was trained or tuned on xView3. The rule, set after looking at one scene and
before the rest: the network is better only if all three training runs score a higher F1
than CFAR at its best threshold on these scenes. It didn't say at which threshold the runs
count. The stricter reading, chosen after seeing the results, is the one set on the Danish
windows.

| | Found | False | F1 |
| ------------------------------------------------ | ----- | ------ | ----- |
| CFAR, 10 dB | 8,812 | 56,906 | 0.216 |
| **network, threshold set on Danish windows** | 9,308 | 30,555 | **0.335** |
| other two training runs, the same way | 9,314; 9,089 | 33,552; 30,582 | 0.318; 0.328 |
| CFAR at its best threshold here, 18 dB | 5,173 | 3,769 | 0.418 |
| three runs at their best thresholds here, 0.55 to 0.6 | 6,844 to 7,084 | 6,581 to 7,191 | 0.462 to 0.473 |

So, read that way, the rule is not met. At the thresholds both came with, the network beats CFAR in 47 or
48 of the 50 scenes, but the threshold set on Danish windows lets through too many false
detections here, and CFAR tuned on these scenes does better. Tuned on them too, all three
runs beat it, but with thresholds picked on the scenes they are scored on. 12 of the 50
scenes hold about 60% of the network's false detections; whether these are clutter or
vessels without a label hasn't been checked.

Found, at the thresholds both came with:

| | CFAR, 10 dB | network |
| --------------------------- | ----- | ----- |
| vessel under 30 m | 52% | 61% |
| vessel 30 to 100 m | 77% | 79% |
| vessel 100 m or more | 87% | 89% |
| vessel, length unknown | 38% | 42% |
| not a vessel | 53% | 54% |
| within 2 km of the shore | 37% | 31% |

The network finds fewer near the shore than CFAR, and doesn't tell vessels from other
objects at sea, such as fixed ones.

Why fewer near the shore? The saved detections and the labels give four reasons for the
4,364 labels within 2 km of it; the images are deleted, so none could be looked at:

- **Crowding.** Half of these labels have another within 200 m, and a quarter three or
  more; farther out, 19% have one. A detection counts for one label, and neither detector
  separates objects that close: of the crowded labels the network finds 9 to 19%, CFAR 16 to
  29%. Of those with no other within 200 m, it finds 48% and CFAR 53%.
- **Lower scores beside land.** Where a label stands alone and CFAR shows a spot of 10 to
  12 dB, the network has a detection within 200 m for 35 to 41% of those under 250 m from the
  shore, and for 85 to 89% beyond 2 km, over the three training runs; brighter and fainter
  spots show the same. From 250 m to 2 km it is mostly other objects that score lower:
  vessels of 12 dB or more are found as often as farther out, 88 to 91% against 87 to 93%.
  That fits the training, where bright spots at fixed places count as sea. Under 250 m the
  likely cause is that training gives no weight to the 200 m along the coast, so the
  network never learned what a ship beside land looks like. The Danish windows show it too:
  between 50 and 200 m from land the three runs find 3 to 5 of 21 reporting ships, against
  93% on the open sea.
- **Weak detections.** For 17% the network has only a detection under its threshold, of 0.05
  to 0.2. That is the most a lower threshold near land could add, at a cost in false
  detections that the saved detections can't show.
- **Nothing there.** For 28%, neither CFAR at 8 dB nor the network at 0.05 has anything
  within 200 m.

So a lower threshold near land would help little. Finding more takes training on the coastal
strip, and telling close objects apart.

A first trial of such training used the same recipe with 50 m in place of 200 m, in three
runs, judged by rules set beforehand. On the open sea of the 16 Danish test windows it does
no harm: with as many unmatched detections it finds 334 to 338 of the 359 ships, against 333
to 335. Between 50 and 200 m from land it finds 10 to 12 of the 21 reporting ships at its own
thresholds. With at most 100 unmatched detections there it finds 9 to 12, against 3 to 5
before and CFAR's 8. Twenty-one ships are an indication, not a measurement, and the strip
adds only 24 ships to the 553 the network learns from.

On xView3, which has 1,121 labels under 250 m from the shore, the trial fails the rule set
beforehand, so the shipped network is unchanged. At its own thresholds it has a detection
within 200 m of 43 to 47% of those labels, against 36 to 38%, but with 61,000 to 75,000
detections off every label, against 29,000 to 32,000, and an F1 of 0.18 to 0.20. With its
thresholds raised until it has as many detections off every label as the shipped runs, it
reaches 32% of those labels against 37%, where a gain of 5 points was required, and its F1 is
0.28 against 0.33, where a fall of at most 0.01 was allowed. Where the extra detections lie
wasn't measured. A likely cause is the land mask: xView3 scenes are masked here by their
bathymetry on a 500 m grid, which leaves land and structures in what counts as sea, and a
network trained close to land may answer there.

xView3 is under CC BY-NC-SA 4.0 (Paolo et al.,
"xView3-SAR: Detecting Dark Fishing Activity Using Synthetic Aperture Radar Imagery",
NeurIPS 2022); only scores from it are published here, and none of it is in the repository
or the models. `detect` saves what CFAR, at several thresholds, and the models find in each
scene, about 3 minutes a scene on an M1 Pro, so the 2.5 GB of images can be deleted; `score`
scores the saved detections:

```sh
X="uv run --group sentinel1 python scripts/xview3.py"
$X detect data/xview3/validation --models models/radar/ships.pt --out data/xview3/detections
$X score data/xview3/detections --labels data/xview3/validation.csv --curve
```

```sh
S1="uv run --group sentinel1 python scripts/sentinel1_detector.py"
$S1 fixed data/sentinel1/train/* data/sentinel1/val/* --out data/sentinel1/fixed.json
$S1 prepare data/sentinel1/*/* --fixed data/sentinel1/fixed.json
$S1 train --train data/sentinel1/train --val data/sentinel1/val   # 45 min on an M1 Pro
$S1 evaluate data/sentinel1/test --calibrate data/sentinel1/train \
    --history data/sentinel1/*/*   # only days before each scene's are used
$S1 export                         # models/radar/ships.onnx for `groundtruth radar`
```

### A threshold for other seas

The model's threshold of 0.2 was set in Danish waters. In other seas it lets
through many false detections, and a higher one serves better:

| Threshold | xView3, 50 scenes: found of 15,790 | false | F1 | Danish waters, 16 windows: found of 359 | unmatched |
| ---- | ----- | ------ | ----- | --- | --- |
| 0.2 | 9,308 | 30,555 | 0.335 | 335 | 442 |
| 0.55 | 7,084 | 7,191 | 0.471 | 316 | 119 |

The 0.55 was picked on these xView3 scenes. Set instead on scenes at least 200 km from the
ones it is judged on, one fixed threshold (0.49 to 0.60) scores an F1 of 0.444 to 0.456 over
the three training runs.

Can the threshold adapt by itself? Four ways of scoring a detection lower where many weak
ones lie around it were tried on xView3, each set on other sea areas than it was judged on.
All beat one fixed threshold, the best with an F1 of 0.585 to 0.609 over the three runs; it
also uses the estimated length. The 50 scenes hold only eight separate areas, and it found
less within 2 km of the shore. A check in Danish waters, by a rule set beforehand, then
failed: with as many unmatched detections it found 330 or 331 of the 359 reporting ships
instead of 333 to 335, where a loss of one point was allowed and two of the three runs lost
more, and at the cutoff set on xView3 it found 304 to 322. So the default stays as it is.

## Ships in Sentinel-2 images

A detector trained on AIS reports alone, with no one labeling an image, finds 91% of the
reporting ships on days it wasn't trained on, in the waters it was trained in. In US waters,
which it had never seen, it finds 72 to 76%, with twice as many unmatched detections. Near
Piraeus, at its own threshold, it does no better than a simple brightness baseline, in a test
weakened by missing reports.
`groundtruth optical` runs it.

**A first look** showed that the reports can label the images. `scripts/sentinel2_ais.py`
reads a window of a Sentinel-2 image from the Planetary Computer, with its clouds and water,
and places each reporting ship where it was when the satellite passed. On six windows of the
Kattegat, Skagerrak and Great Belt, from 15 July and 12 December 2026:

- **The reports fit the images.** 33 larger ships under way lay a median 13 m from their
  predicted place, about one pixel.
- **Small boats show too.** 203 of 211 ships under 15 m have a spot within 100 m that is
  brighter, in near infrared, than at 95% of empty places nearby.
- **So does much else.** Marking every spot brighter than the sea around it, the simple
  baseline a trained detector must beat, leaves many without a reporting ship:

| Brighter than the sea by | Found | Unmatched per 1,000 km² |
| ------------------------ | ----- | ----------------------- |
| 10 standard deviations | 340 of 362 (94%) | 683 |
| 20 | 300 of 362 (83%) | 212 |
| 50 | 174 of 362 (48%) | 55 |

What the unmatched spots are hasn't been checked: boats without AIS, waves, wakes, algae or
cloud edges are all possible. With so many spots, some ships are paired with one by chance.
Only two days were tried, and 32 of the 362 ships are from December.

```sh
S2="uv run --group sentinel1 python scripts/sentinel2_ais.py"
$S2 scene 2026-07-15 --bbox 10.6 55.5 11.6 56.1 --name kattegat
uv run --group sentinel1 python -I scripts/sentinel1_ais.py ais data/ais/aisdk-2026-07-15.zip \
    data/sentinel2/2026-07-15_kattegat
$S2 look data/sentinel2/*       # how far each reporting ship stands out
$S2 baseline data/sentinel2/*   # every bright spot on the clear open sea
```

**The detector** (`scripts/sentinel2_detector.py`) is the radar detector's network with four
channels: blue, green, red and near infrared, each relative to the sea around it. Each
reporting ship is a label at its bright spot. Clouds, surf, foam and spots that are bright in
the same place on other days are examples of no ship. A small spot on its own may be a boat
without AIS, so it counts as no ship with a quarter of the weight.

It was trained on 23 windows with 853 labeled ships, with its threshold set on four from
other days, and tested on 13 from seven more days, with 384 reporting ships on 36,848 km² of
clear open sea. The baseline takes each connected bright area as a ship, unless it is too
large or has others close by, with those limits tuned on the training windows. The rule, set
before any training: the network is better only if each of three training runs finds at least
5 percentage points more of the ships than the baseline does with as many unmatched
detections. The test windows were evaluated once:

| Of 384 ships | Found | under 30 m | Unmatched per 1,000 km² | Baseline, as many unmatched |
| ------------ | --------- | ---------- | ---- | --------- |
| run 1 | 350 (91%) | 180 of 197 | 26.1 | 274 (71%) |
| run 2 | 351 (91%) | 177 of 197 | 22.3 | 258 (67%) |
| run 3 | 351 (91%) | 177 of 197 | 27.5 | 279 (73%) |

So the rule is met, by 19 to 24 points. The lead is largest where few unmatched detections are
allowed:

| Unmatched allowed per 1,000 km² | Network, three runs | Baseline |
| --- | ---------- | --- |
| 10 | 323 to 337 | 187 |
| 20 | 343 to 351 | 248 |
| 40 | 352 to 356 | 311 |
| 80 | 359 to 364 | 325 |
| 160 | 364 to 367 | 325 |

The runs find 65 to 67 of 77 ships of 30 to 100 m, and 87 to 89 of 92 longer ones. Their
lengths have a median error of 10 to 11%. For ships of 250 m and more the estimate is
[far too short](#what-the-galveston-series-shows) in the two bays checked. The model kept
is run 3, the best on the validation windows.

What to know about these numbers:

- **The first setup was not good enough.** On the validation windows it led the baseline by
  only one to four of 93 ships. Two changes followed, chosen there and before the test: less
  strict labels for the middle of long ships, and the small weight for spots on their own,
  which had been left out of the training.
- **The days are new, the places are not.** All windows lie in the same Danish waters. 270 of
  the 384 are of ships whose reports are in none of the training windows; the runs find 94
  to 95% of those, and 82 to 84% of the others. In [other seas](#in-other-seas) it does worse.
- **Unmatched doesn't mean false.** 82 to 86% of the unmatched detections are small spots on
  their own, such as boats without AIS or waves. Which they are hasn't been checked.
- **Some days are much harder.** Unmatched detections range from 3 per 1,000 km² in one window
  to 70 to 105 in another, the one with the most bright spots, on 21 November.
- **Only clear sky and open sea count:** more than 200 m from land, and not under a cloud.
  Patches of the cloud map of up to 0.04 km² count as clear, as many are bright ships.
- **Sea far from the coast was left out** of all the windows here, of the radar ones above and of
  those in other seas below. The land-cover map ends some way offshore, and what lies beyond
  counted as land: 17 to 28% of three of the five Danish areas and up to 42% of the US ones, none
  near Piraeus. Ships and areas were counted on the same sea, so the rates hold for the rest.
  Windows read now include it, and place more of the ships that report seldom, so figures come
  out differently when measured again, most of all near Piraeus.

```sh
S2D="uv run --group sentinel1 python scripts/sentinel2_detector.py"
$S2D prepare data/sentinel2/train/* data/sentinel2/val/* data/sentinel2/test/*
$S2D train --train data/sentinel2/train --val data/sentinel2/val   # 40 min on an M1 Pro
$S2D evaluate data/sentinel2/test --tune data/sentinel2/train
$S2D export                        # models/sentinel2/ships.onnx for `groundtruth optical`
```

### In other seas

The same three networks, with nothing retrained and their thresholds unchanged, were tested on
12 windows from US coasts in 2024: two days each off Los Angeles, Galveston, Miami, New York and
the mouth of the Chesapeake Bay, and in the Strait of Juan de Fuca. The ships are those in the
public AIS records of [MarineCadastre](https://marinecadastre.gov/ais): 602 on 35,907 km² of
clear open sea. The rule was the same, the baseline kept the limits tuned in Denmark, and
windows, days and rule were fixed before any image or ship report was read. The windows were
evaluated once, and none was left out:

| Of 602 ships | Found | under 30 m | 100 m or more | Unmatched per 1,000 km² | Baseline, as many unmatched |
| ----- | --------- | ---------- | ---------- | ---- | --------- |
| run 1 | 434 (72%) | 170 of 259 | 197 of 232 | 54.5 | 389 (65%) |
| run 2 | 455 (76%) | 171 of 259 | 210 of 232 | 57.9 | 394 (65%) |
| run 3 | 438 (73%) | 168 of 259 | 198 of 232 | 56.5 | 392 (65%) |

- **The rule is met, narrowly:** by 7 to 10 points, against 19 to 24 in Denmark. The detector
  still beats brightness alone, but much of its lead doesn't travel.
- **The threshold doesn't hold.** It lets through 54 to 58 unmatched detections per 1,000 km²,
  against 22 to 28 in Denmark. At 40 per 1,000 km² the runs find 401 to 416 ships and the
  baseline 354; at 20, 300 to 315 and 286.
- **Places differ widely.** Run 3, the model kept, finds 101 of 117 ships off Los Angeles, but
  36 of 71 off New York and 10 of 27 off Miami. Its unmatched detections range from 8 per
  1,000 km² in one window off Miami to 123 in one off New York.
- **Most misses score too low rather than not at all.** For 127 of the 164 ships run 3 misses,
  it has a detection within 200 m that scores below its threshold, some of them by chance.
  That suggested training images from more seas would help; a [first
  try](#training-on-two-seas-tested-in-a-third) didn't show it.
- **Fixed objects explain few of the unmatched detections:** 46 of run 3's lie in the same
  place on both days. What the others are hasn't been checked.
- **The ships' places are less exact for long ships.** The US records give a ship's length but
  not where its antenna is, so a ship isn't moved to its center. This holds for network and
  baseline alike. 38 larger ships under way lay a median 7 m from their predicted place.

```sh
# A day's reports, about 300 MB, from https://marinecadastre.gov/ais (GeoParquet)
$S2 scene 2024-10-19 --bbox -95.0 28.85 -94.1 29.45 --name galveston --out data/sentinel2/us
uv run --group sentinel1 python -I scripts/sentinel1_ais.py ais \
    data/ais/ais-2024-10-19.parquet data/sentinel2/us/2024-10-19_galveston
$S2D prepare data/sentinel2/us/*
$S2D evaluate data/sentinel2/us --tune data/sentinel2/train
```

### Training on two seas, tested in a third

Would training on US images as well help in a sea used for neither? Three new networks were
trained with the same settings and seeds on the 23 Danish windows and 8 of the US ones (Los
Angeles, Galveston, Chesapeake Bay and Juan de Fuca), with thresholds set on 4 Danish windows
and the 4 of New York and Miami. The test is a window south of Piraeus, Greece, on 12 days of
2018 and 2019, with 282 reporting ships on 13,733 km² of clear open sea. The rules were fixed
before any detector ran there, and it was evaluated once:

| Of 282 ships | Found | Unmatched per 1,000 km² | Danish-only network, as many unmatched | Baseline, as many unmatched |
| ----- | --------- | ----- | --------- | --------- |
| run 1 | 232 (82%) | 107.8 | 225 (80%) | 227 (80%) |
| run 2 | 225 (80%) | 108.2 | 229 (81%) | 227 (80%) |
| run 3 | 235 (83%) | 108.9 | 227 (80%) | 227 (80%) |

- **The US images didn't help by the rule,** which asked each run for 5 points more than the
  Danish-only network of the same seed. The differences are −1 to +3 points. With 40 unmatched
  per 1,000 km² the new networks find fewer ships, 113 to 130 against 150 to 159. So the model
  kept is still the one trained on Danish images.
- **No network beats the baseline by the rule** at its own threshold, old or new. On three winter days dark
  water is cut off at the lowest value, which upsets the baseline; without them it finds 190 of
  231 ships, and the new networks 182 to 188.
  Where few unmatched detections are allowed, networks do lead: at 20 per 1,000 km² on all 12
  days, the Danish-only ones find 115 to 130 ships, the new ones 70 to 89 and the baseline 50.
- **The threshold doesn't hold:** 108 to 109 unmatched per 1,000 km², where 20 to 60 were asked.
- **But many ships there are missing from the reports,** which weakens this test. Of 415
  detections run 3 takes for ships of 100 m or more, 101 have no report within 200 m in the 15
  minutes before and after, and 70 only reports too far apart in time to place the ship. In the
  Danish test windows it is 2 of 137. Of 48 unmatched detections looked at by eye, drawn at
  random from those not in the same place on other days, many are plainly large ships. So the unmatched count there is no measure of false alarms, and
  a detector is charged for finding such ships. This was seen after the test, and changes none
  of the figures above.
- **Little is lost in Danish waters.** On the 13 test windows, used before, the new networks find
  337 to 343 of 384 ships, and the Danish-only ones 337 to 345 with as many unmatched.

The reports are the [Piraeus AIS dataset](https://doi.org/10.5281/zenodo.6323416) (CC BY 4.0) by
Tritsarolis, Kontoulis and Theodoridis (Data in Brief 40, 2022, 107782), from one receiver, with
no ship lengths and many days without reports.

```sh
# data/ais/unipi_ais_dynamic_2018.zip, a year of reports; 2019-..._piraeus works the same way
$S2 scene 2018-06-05 --bbox 23.35 37.65 23.85 37.95 --name piraeus --out data/sentinel2/piraeus
uv run --group sentinel1 python -I scripts/sentinel1_ais.py ais \
    data/ais/unipi_ais_dynamic_2018.zip data/sentinel2/piraeus/2018-*
$S2D prepare data/sentinel2/piraeus/*
$S2D evaluate data/sentinel2/piraeus --tune data/sentinel2/mixed/train \
    --model models/sentinel2/mixed_s0.pt --against models/sentinel2/final_s0.pt
```

### Are a sea's reports complete?

The Piraeus test showed that a sea has to be checked before it is used. `reports` does that
without any network, which could favor seas where it does well: it takes long, narrow, bright
shapes of 100 m or more that lie alone on the clear open sea, without a long wake and not in the
same place on another day, and counts how many have a reporting ship within 200 m. At least 85%
must, of at least 30 shapes:

| Windows | Large ship shapes with a report | |
| ------- | --------- | --- |
| Danish, training and validation (limits set here) | 145 of 150 (97%) | complete enough |
| Danish, test | 56 of 57 (98%) | complete enough |
| US | 135 of 150 (90%) | complete enough |
| Piraeus | 157 of 194 (81%) | not complete enough |
| Rotterdam, 10 August and 1 September 2025 | 38 of 49 (78%) | not complete enough |

- **It speaks for large ships only.** Smaller boats often needn't report, so detections without
  a report still aren't all false.
- **A sea can pass while a part of it doesn't.** Off New York it is 6 of 12, too few to tell.
- **Ships at anchor are placed by reports up to 2 hours before and after the pass,** if both put
  them in the same place, within 200 m and slower than 1 knot. With known reports hidden for 15 to
  60 minutes on each side, at most 0.1% of the ships off Rotterdam were placed over 200 m off, and
  at most 2.8% near Gibraltar. When first measured, ships whose reports were over 10 minutes apart
  were left out, and it was 127 of 194 near Piraeus. The Danish and US rows use only 15 minutes on
  each side, as no more of those reports were kept.
- **A first version failed the US windows,** at 82%: nearly all its shapes without a report there
  were small, fast boats with long wakes. The limit on wakes was added because of that. Its
  value was set on the Danish windows, and the 85% was fixed before any other sea was measured,
  but US and Piraeus are no fresh test of the check.

**No third sea passed.** The [dataset of 11 port areas](https://doi.org/10.5281/zenodo.25011020)
(CC BY 4.0) by Hadjipieris, Dimitriou and Rotsides holds ship reports from receivers on shore.
Six of its seas were checked on clear days in June and September 2025, and no detector was run on
any. Two days each off Limassol (13 of 18) and near Gibraltar (12 of 21) were too few for a
verdict, but 85% was already out of reach at 30 shapes. Cape Town (5 of 6), Gdansk (4 of 5) and the
Solent (8 of 9) had too few large ships. Off Rotterdam, reports are plentiful but come and go for
ships at anchor, which prompted the rule for them. With it, the four days in June it was chosen on
reach 63 of 69 (91%). So it was tested on new days, with rules fixed before any was read, and
failed: at least nine of the eleven shapes without a report are plainly ships. A third day, 25
August, was left out for clouds over 11% of its sea; with it, it would be 64 of 77 (83%).

```sh
$S2D reports data/sentinel2/piraeus/*   # needs each scene's image and reports, not `prepare`
```

### Ships in a bay over three and a half years

Does a count over time show a change that is known to have happened? From late 2020 to 2022
ships waited at anchor in San Pedro Bay for a berth in Los Angeles or Long Beach.
`scripts/ship_counts.py` takes a window and a period, reads only that window from the
[Planetary Computer](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a) for
each pass, the cloud map first and the bands only if at least 90% of the open sea is clear,
and has `groundtruth optical` search it. It keeps each day's report and deletes the image.
Here the window is 32 × 30 km with 763 km² of open sea, and the period July 2019 to
December 2022: 242 passes, of which 127 were searched, about 48 MB of image a day and 6 GB
in all. Of the 127 days, 61 are counted: 28 are in sun glint and 38 more have too many
small clouds scattered over them, by two rules made later, [one](#a-rule-for-sun-glint) for
glint and [one](#a-rule-for-scattered-clouds) for clouds.

The count of a day is the detections of an estimated 100 m and more, one of any two within
200 m, without those at a fixed place: one with a detection of any length within 50 m on
80% of the days. Smaller detections are left out: small boats mostly don't report their
positions, so nothing checks them, and with them a day has 42 to 378 detections. The usual
range is set on the 11 counted days from July 2019 to June 2020, counts of 12 to 25 with a
median of 16. A month with two or more counted days is unusual if its median count is above
28: that median plus three times the days' spread. The spread is 1.4826 times the median
distance from the median, here 1, and is taken as no less than the median's square root,
here 4.

These rules were written down before any image was read, but for four, changed or added
after a result. Fixed places were first judged from the large detections alone, and none
was found: the three there are, one of them looked at and a platform, are estimated at
under 100 m on too many days. As first counted, the usual median was 18, the limit 31.3 and
a day's count 0 to 3 higher, with the same months unusual. And every searched day was first
a counted day. With all 127, the usual range stood on 27 days with counts of 10 to 34, the
median and the limit were the same, and the unusual months were January 2021 and ten
more: December 2020 and February to November 2021 without July. By the two changed rules
79 days were counted, the usual range stood on 15 days with counts of 12 to 29, a median
of 17 and a limit of 30.3, and those ten months were unusual, none before and none after.
The predictions below were judged on that.

The rule for sun glint came third and changes more. It takes 18 of the 79 days, from late
April to early August, and four of the 15 usual days: 23 July 2019 with 17, and 3, 13 and
23 May 2020 with 28, 29 and 20. Without those the usual days lie closer together, and by
the rule as it was the limit fell from 30.3 to 21: three times the days' own spread, and
at least 5. With that, November 2020 and six months of 2022 were unusual.

So the fourth change is to the limit itself. Eleven days within 1 of their median don't
show a sea that steady, and the spread now has a floor: the square root of the median,
which is how much a count of ships that come and go independently spreads. The limit is
28, and [it no longer turns on a few days](#a-usual-range-that-doesnt-turn-on-a-few-days).
The figures here are by all four rules. `--glint-deg 0` counts the days in glint again,
and with `--cloud-km2 0` too, every searched day.

Median count of each month, with its counted days in brackets, unusual months in bold:

| Month     | 2019   | 2020       | 2021         | 2022         |
| --------- | ------ | ---------- | ------------ | ------------ |
| January   |        | 12 (1)     | 58 (1)       | **29.5** (2) |
| February  |        | 17 (1)     | **52** (4)   | **30** (2)   |
| March     |        |            | **50.5** (4) | 22.5 (2)     |
| April     |        |            | 49 (1)       | 24.5 (4)     |
| May       |        |            |              |              |
| June      |        |            |              |              |
| July      |        |            |              |              |
| August    |        | 14.5 (2)   | 67 (1)       | 23 (3)       |
| September | 15 (3) | 12.5 (2)   | **67** (3)   | 22 (3)       |
| October   | 17 (3) | 19 (1)     | **63.5** (2) | 28 (1)       |
| November  | 21 (1) | 24 (5)     | **54** (2)   | 18 (1)       |
| December  | 15 (2) | **41** (3) | 43 (1)       |              |

- **The count shows the queue.** The rule asked for January to October 2021 to be unusual,
  and for at most one unusual month in the first year. Judged before the rule for sun
  glint, every month from December 2020 to November 2021 with two counted days was unusual,
  ten months, and none before. By the rules as they are now the 21 counted days from
  14 December 2020 to 19 December 2021 have 41 to 69, where the usual days have 12 to 25,
  and no month of the first year is unusual. The highest day is 15 September 2021 with
  69, and the six days from late August to October 2021 have 61 to 69. May to July have
  no counted day in any year, and April and August 2021 one each.
- **January and February 2022 are unusual by little,** with medians of 29.5 and 30
  against a limit of 28. Nobody predicted that. With the days in glint counted the limit
  is 30.3 and neither is. November 2020 with 24, and March, April, August and September
  2022 with 22 to 24.5, are above the usual median of 16 and under the limit. There may
  well be more ships there than in the usual year: on the checked days, 11 ships of 100 m
  and more reported in December 2019, and 16 to 23 on five days from June to September
  2022. Eleven usual days can't show a difference of that size.
- **It follows the published counts in shape, not in number.** The Marine Exchange of
  Southern California counted container ships: 40 at anchor in February 2021, nine some
  months later, 37 in mid-August, and 73 waiting on a Sunday in mid-September, 36 of them
  drifting because the anchorages were full
  ([FreightWaves](https://www.freightwaves.com/news/record-shattered-61-container-ships-stuck-waiting-off-california),
  [Fresh Fruit Portal](https://www.freshfruitportal.com/news/2021/08/19/number-of-container-ships-anchored-off-southern-california-close-to-breaking-2021-record/)).
  The count here is of large ships of every kind inside one window, with some 17 on a usual
  day, so the two can't be set against each other ship for ship. Its low among the counted
  days of 2021 is 43 on 19 December. The summer days, which had counts down to 27 on
  12 June, when 27 ships reported, are in glint and left out.
- **The fall at the end of 2021 is the queue moving, not ending.** Under a new queuing
  process ships waited outside the region's air basin, and the Port of Long Beach gave 30
  ships at anchor off the coast on 9 December 2021, after more than 80 the month before
  ([NBC Los Angeles](https://www.nbclosangeles.com/news/local/with-change-in-queuing-process-port-complex-reduces-ships-off-coast-to-30/2776173)).
  The count falls from 58 on 24 November to 43 on 19 December, and to 32 and 27 on the two
  counted days of January 2022. Ships waiting beyond the window are not in it.
- **A smaller rise isn't marked.** In late April 2020 the Coast Guard counted 27 oil
  tankers at anchor off Los Angeles and Long Beach
  ([MarineLink](https://marinelink.com/amp/news/surge-oil-tankers-anchor-off-california-477901),
  24 April 2020). April 2020 has no counted day: its three searched days, with 19, 29 and
  34 on 23 April, each have more scattered clouds than the rule allows. Three days of May
  were counted before the rule for sun glint, with 28, 29 and 20, the first two the highest
  of the first year. They are in glint, so now the count has no day from March to July
  2020, and of this rise it shows nothing.

What the count is, checked three ways:

- **Against ship reports,** on three days. On the two days of 2024 used in
  [other seas](#in-other-seas), from the detections saved then: the count in this window is
  22 and 22, fixed places included, as two days can't show them, and 21 and 20 of those lie
  within 200 m of a reporting ship. Of the 24 and 18 reporting ships of 100 m and more, 17
  and 18 are counted. On 3 July 2019, a searched day of the series that the rule for
  scattered clouds leaves out: each of its 14 large detections away from fixed places lies
  on a reporting ship, and each of the 10 reporting ships of 100 m and more has one.
- **By eye,** on 15 September 2021, a day with 69: in the part of the picture looked at,
  with 41 of them, each lies on a ship at anchor, and two ships have two marks. In all 1,992
  counted marks, 79 pairs lie 200 to 350 m apart, which a long ship marked at both ends
  would give, or two ships side by side.
- **By repeating a search.** The image of 15 September 2021 read again has the same
  checksums as in its report, and `groundtruth verify` finds its 259 detections again.

What it doesn't show:

- **Large ships underway are found less often.** With ship reports, in the 12 windows of
  [other seas](#in-other-seas): of the reporting ships of 100 m and more, 124 of 140 lying
  still are found, and 15 of 22 moving at 5 knots and more. Most of the moving ones missed
  stand out little from the sea. A queue at anchor is the easy case.
- **Fast boats on a rough sea are missed, and some count as large.** On 3 July 2019 the
  ships at anchor are marked, but four bright streaks farther out are not: three score 0.09
  to 0.18, under the threshold of 0.3, and one has no detection at all. By eye they pass for
  ships of 150 m and more. By that day's ship reports they are a ferry of 41 m, a yacht of
  34 m, a boat of 11 m and one of unknown length, at 20 to 26 knots: most of each streak is
  wake. None of the 17 reporting vessels that day that are under 50 m, or moving and of
  unknown length, is found, where in the 12 windows of 2024 two thirds of the reporting
  vessels under 30 m are, and ferries like this one off Los Angeles each of four times.
  Changing one thing at a time in the image points to the sea and the wake: the sea there
  varies by some 95 digital numbers, against the 30 or so the detector's input was scaled
  for. On a quiet sea and without the wake, all four score 0.46 to 0.60, and with either
  alone, one of the four reaches 0.3. With blue and green lowered to the red of the hulls at
  anchor they score 0.31 to 0.76. The two ships at anchor tried keep 0.50 and more under
  every change. And the length of a fast boat takes in its wake: of 34 reporting boats under
  50 m at 15 knots and more in those 12 windows, 23 are found and 5 have a detection of
  100 m and more.
- **Cloudy weeks and summers.** 181 of the 242 passes are left out, 115 with under 90% of
  the open sea clear, 28 in sun glint and 38 for their scattered clouds. Fourteen of the 42
  months have no counted day and ten have one, December 2021 among them. Nothing is known
  of a day that isn't counted, and both rules are cautious ones: 20 September 2021, with 70
  between days of 69 and 61, is left out for its clouds, and 22 June 2021, in glint, had
  all 38 of its reporting ships counted.
- **Kinds of ship, and one place.** The count doesn't tell a container ship from a tanker,
  and this is one bay with a large and well-reported change.
  [Off Galveston](#the-same-count-off-galveston), where nothing was known beforehand, the
  count first failed its check, and a change among container ships there doesn't show
  in it. [A count of long ships](#a-count-of-long-ships) by their measured shapes shows
  a rise there and the queue here. Its first check, on cloudy days, held in one of four
  predictions, its second, with the cut moved, in all four, and its third, at San Pedro
  Bay, in all four.

The reports of the searched days at these two places and a
[third](#where-nothing-checks-it-the-south-end-of-the-suez-canal), 284 in all, the lists of
all passes, the counts, the checks and the shapes measured at each detection, with the
sea's spread under them, are published as the
[groundtruth-ship-counts](https://huggingface.co/datasets/stefanlojka/groundtruth-ship-counts)
dataset, 39 MB, so the count can be made again without reading an image. Each report holds
the checksums of what the detector read, and `groundtruth verify` repeats a day from its
report and the image read again: for 20 September 2021, with the report downloaded from the
dataset, all 517 detections were found again with the same scores. The reports of
[radar passes](#radar-against-ship-reports) at two of the places, 144 more, are under
`radar/` there.

```sh
S="uv run --group sentinel1 python scripts/ship_counts.py"
$S fetch 2019-07-01 2022-12-31 --bbox -118.30 33.50 -117.95 33.77 \
    --out data/sentinel2/counts/san_pedro_bay    # about 75 minutes; goes on where it stopped
$S report data/sentinel2/counts/san_pedro_bay --usual 2019-07-01 2020-06-30 --days
# A day against that day's ship reports, a daily file of marinecadastre.gov/ais; with
# --cloud-km2 0 --glint-deg 0 every searched day is a counted day, as this one was at first:
$S check data/sentinel2/counts/san_pedro_bay data/ais/us2019/AIS_2019_07_03.zip \
    --cloud-km2 0 --glint-deg 0
```

### The same count off Galveston

San Pedro Bay was the easy case: a large change, known beforehand. Off Galveston, Texas,
ships wait at anchor for Houston, Texas City and Galveston, and what the count would show
there was not known. The window is 34 × 33 km with 1,134 km² of open sea, placed where the
large reporting ships lay still on the two [test days of 2024](#in-other-seas). Period,
detector and count are those of San Pedro Bay. With no usual year to name, the usual range
is set on all counted days, and a month can be unusually high or low.

The check was fixed beforehand too. Eight days are picked from the counts alone, spread
evenly from the lowest count to the highest, and on each the count is compared with the
ships of 100 m and more that reported by AIS on the clear open sea when the satellite
passed. Two claims: the count follows the reported number, with a rank correlation of 0.8
and more over the days, and it is about that number, within 25% or 5 on six of the eight.

As first counted, every searched day was a counted day: 246 passes, 101 of them searched,
5.7 GB read. The median was 56 a day, with days from 28 to 91, and no month was unusual.

**Both claims failed.** One of the eight days couldn't be checked: the reports of 2 July
2022 have a gap over the western Gulf from 12:30 to 23:00 UTC, and the pass was at 17:05.
No day was picked in its place. On the other seven:

| Day | Open sea clear | Count | Reporting, 100 m and more | of them counted | Count on a reporting ship |
| --- | --- | --- | --- | --- | --- |
| 26 October 2019 | 92% | 28 | 38 | 23 | 24 |
| 4 November 2020 | 100% | 71 | 45 | 44 | 70 |
| 24 December 2020 | 100% | 52 | 43 | 35 | 52 |
| 10 October 2021 | 100% | 65 | 61 | 56 | 62 |
| 13 May 2022 | 91% | 91 | 48 | 34 | 36 |
| 30 September 2022 | 100% | 54 | 49 | 49 | 50 |
| 29 December 2022 | 100% | 58 | 57 | 51 | 56 |

The rank correlation was 0.46, and the count was within the margin on four of the seven
days. What went wrong was looked at afterwards, so these were explanations and not tested
claims:

- **Clouds that pass the clear rule.** The two days farthest off are the two least clear,
  both within the rule of 90%. On 13 May 2022 small clouds are scattered over the whole
  window: 55 of the 91 counted lie on no reporting ship, and of six looked at, five are
  clouds and one is a fast boat with its wake. A cloud of up to 0.04 km² counts as clear
  sky, so that a ship the cloud map takes for a cloud isn't lost, and that lets them
  through. On 26 October 2019 a bank of cloud lies over the anchorage nearest the port: 15
  of the 38 reporting ships aren't counted.
- **Ships without a length in the reports.** On the two days of late 2020, 24 and 20 of the
  reporting ships on the open sea have no length, against 1 to 7 on the other days. On
  4 November 2020, 70 of the 71 counted lie on a reporting ship, 22 of them on one of
  unknown length. There the reported number is too low, not the count too high.
- **On the five clear days** 290 of the 300 counted lie on a reporting ship, and 235 of the
  255 reporting ships of 100 m and more are counted.

### A rule for scattered clouds

The first explanation was made into a rule, and the rule was checked on days picked anew.

What the cloud maps of the 101 searched days show, all of it looked at freely: mark by mark,
the map doesn't tell a cloud from a ship. On 13 May 2022, all but three of the counted
marks on no reporting ship lie on pixels it calls water, with none it calls cloud within
200 m. Day by day it does tell. Take the patches of up to 0.04 km² that the map calls cloud, on the open
sea, with no detection within 200 m: the patches the clear rule forgives, without those
that are ships. The five checked days that agreed with the ship reports have 0, 1, 12, 26
and 47 of them, and the two that didn't have 981 and 1,587. A day called 99% clear can have
873.

**The rule:** a searched day is counted only if it has at most one such patch to 10 km² of
open sea, here 113. Fixed places and the usual range are taken from the days counted. The
limit is a choice between 47 and 981, not a measured value.

**The check,** written down before any new ship report was read: from the days of 2021 and
2022 that the rule keeps, without those drawn for the first check, eight are picked from
the counts alone, spread evenly from the lowest to the highest. Only those two years,
because the report files of 2019 and 2020 give no length for 20 to 35 ships a day in the
window. A ship with no length in its day's file takes the one it reports in another of the
eight. The claims are the two of the first check: a rank correlation of 0.8 and more, and
the count within 25% or 5 of the reported number on six of the eight days.

| Day | Open sea clear | Small clouds | Count | Reporting, 100 m and more | of them counted | Count on a reporting ship |
| --- | --- | --- | --- | --- | --- | --- |
| 13 January 2021 | 100% | 5 | 56 | 41 | 40 | 53 |
| 9 March 2021 | 99% | 18 | 89 | 72 | 71 | 85 |
| 17 June 2021 | 94% | 66 | 36 | 41 | 30 | 35 |
| 25 September 2021 | 100% | 3 | 74 | 66 | 66 | 73 |
| 5 October 2021 | 100% | 0 | 67 | 59 | 59 | 65 |
| 3 January 2022 | 100% | 9 | 50 | 50 | 47 | 49 |
| 13 January 2022 | 100% | 1 | 53 | 43 | 43 | 44 |
| 15 October 2022 | 100% | 100 | 58 | 51 | 47 | 51 |

**Both claims hold.** The rank correlation is 0.87, and the count is within the margin on
seven of the eight days. Of the 483 counted on these days, 455 lie on a reporting ship,
and 403 of the 423 reporting ships of 100 m and more are counted. So on the days this rule
keeps, a day's count follows the number of large ships that report. On six of the eight
days it is above that number, by 7 to 17.

Looked at afterwards:

- **13 January 2021,** the day outside the margin: 53 of the 56 counted lie on a reporting
  ship, and 12 reporting ships still have no length. Over the eight days the look-up in the
  other files gave 28 ships a length, and 40 on the open sea still have none.
- **13 January 2022:** that day's file has no reports from 17:00 to 17:23 UTC, and the pass
  was at 17:05. Ships lying still before and after are placed, and moving ones are not, so
  the reported number is too low: 9 counted lie on no reporting ship, against 1 to 7 on
  the other days. The day stays, as the rule replaces only a day with no ship placed at
  all. Without it the rank correlation is 0.94 over seven days, with six within the margin.
- **17 June 2021,** the least clear: 11 of the 41 reporting ships aren't counted. Ten of
  them have a detection within 80 m, six scoring under the threshold of 0.3 and four
  estimated at under 100 m. Under thin cloud a ship can be missed where the cloud map
  shows clear sea; whether that is what happened here wasn't checked.

What the check doesn't show:

- **Whether the days left out are worse.** Only days the rule keeps were drawn. It keeps 51
  of the 101 searched days here and 79 of 127 at San Pedro Bay. That was checked next, and
  by their counts [they are not](#the-days-the-rule-leaves-out).
- **Days before 2021,** where the reports have too few lengths to check a count against.
- **The cloud map's own misses.** The rule counts what the map shows. A day with small
  clouds the map shows none of would pass.

### The days the rule leaves out

Are the days the rule leaves out really worse, and from how many small clouds on? A third
check, again written down first: from the 27 left-out days of 2021 and 2022 not drawn
before, eight are picked by their number of small clouds alone, spread evenly from the
fewest to the most, and counted as before the rule, with every searched day a counted day.
Two predictions: the count is within the margin on at most five of the eight, where the kept
days had seven, and the detections on no reporting ship rise with the number of small
clouds, with a rank correlation of 0.5 and more.

| Day | Small clouds | Open sea clear | Count | Reporting, 100 m and more | of them counted | Count on a reporting ship |
| --- | --- | --- | --- | --- | --- | --- |
| 28 April 2022 | 120 | 100% | 76 | 64 | 60 | 63 |
| 8 May 2021 | 151 | 100% | 51 | 49 | 30 | 31 |
| 18 January 2021 | 225 | 100% | 48 | 37 | 36 | 44 |
| 13 April 2022 | 257 | 97% | 37 | 42 | 36 | 37 |
| 7 February 2022 | 527 | 100% | 55 | 46 | 46 | 52 |
| 12 July 2021 | 796 | 99% | 52 | 47 | 37 | 47 |
| 22 February 2021 | 1,221 | 91% | 84 | 71 | 66 | 82 |
| 29 December 2021 | 2,523 | 94% | 43 | 44 | 37 | 39 |

**Both predictions fail.** The count is within the margin on seven of the eight days, as on
the kept days, and its rank correlation with the reported number is 0.83. The detections on
no reporting ship fall with the number of small clouds, with a rank correlation of −0.49:
the two days with the most of them, 13 and 20, are the two with the fewest small clouds.
So the number of small clouds in the cloud map doesn't say how wrong a day is, and by the
measure the rule was checked with, the days it leaves out are as good as those it keeps.
No higher limit comes out of this either: the day nearest the limit has 13 detections on no
ship, more than any kept day.

Looked at afterwards:

- **The left-out days are worse in detail, and the errors cancel.** Of their 446 counted
  detections, 51 lie on no reporting ship, against 28 of 483 on the kept days, and 52 of
  their 400 reporting ships of 100 m and more aren't counted, against 20 of 423. On 8 May
  2021 the count of 51 is 2 from the 49 that reported, with 20 detections on no ship and 19
  ships not counted. Those 20 lie 700 m and more from the nearest reporting ship, so they
  aren't ships placed wrongly, and the cloud map calls that day fully clear.
- **What the rule does keep out** are the three days with the most detections on no ship
  of all 23 days checked here: 55 on 13 May 2022, 20 and 13. All three are of late April and
  May, and no kept day has more than 9. It leaves out many good days to do so.
- **The first check failed mostly for another reason.** Of its three days outside the
  margin, one was the cloudy 13 May 2022, one a day with a cloud bank over an anchorage,
  and one a day of 2020 on which 24 reporting ships had no length. The later checks draw
  only from 2021 and 2022 and look missing lengths up, and with that the count holds on
  14 of 16 days, kept or not.
- **Two files are thin at the pass.** On 18 January 2021, the day outside the margin, 10
  reporting ships still have no length, as on 13 January. The file of 7 February 2022 has
  few reports from 17:00 UTC on, five minutes before the pass.

The rule stays as it is for now, as written down before the check: it is the only limit
that was checked, and the published counts are by it. What this check says is that its
price, half the searched days, buys cleaner days and not better counts. `--cloud-km2 0`
turns it off.

### What the Galveston series shows

The series by this rule and the later [rule for sun glint](#a-rule-for-sun-glint), which
leaves out six more days of May and June: 246 passes, 101 searched, 45 counted. The median
is 58 a day, with days from 46 to 89, and the years' medians are 52, 62.5, 62.5 and 57.5.
No month is unusual: of the 15 months with two counted days, the medians run from 51 in
November 2019 to 79 in March 2021, against limits of 31.3 and 84.7. Eighteen of the 42
months have no counted day. Up to two of a day's large detections lie at a fixed place.

**What was published for these waters, and what the count shows of it.** Looked up after the
count, so nothing here was tested. Port Houston's weekly terminal reports give the container
ships at anchor for its two terminals: 4 to 6 in October and November 2021, 15 at the end
of March 2022, 28 on 5 September 2022 and 8 by 19 December 2022
([report of 5 September 2022](https://porthouston.com/wp-content/uploads/2022/12/Terminal-Status-Report-9.5.22.pdf)).
The ship reports for the window have that change. Of the reporting ships of 100 m and more
lying still on the seven days of the first check, the cargo ships of 250 m and more number
0, 1 and 2 on the three days of 2019 and 2020, 4 on 10 October 2021, 6 on 13 May 2022, 11
on 30 September 2022 and 9 on 29 December 2022, and those of 2022 carry the names of
container lines. The count doesn't have it: on 30 September 2022 it is 52, under the
median, because 20 tankers lay still that day where the other six days have 23 to 40. A count of all large ships together shows a change
in one kind only if the others hold steady, and here tankers are most of the ships and
vary more than the container queue grew.

**The saved reports can't tell the kinds apart, by length or by place.** Container ships
are long, so a count of the long detections alone might have shown the queue. It doesn't,
because the detector's estimated length stops rising near 190 m. On the 15 days with ship
reports, for the reporting ships of 100 m and more with a detection within 200 m:

| Reported length | Ships | Estimated length, median |
| --- | --- | --- |
| 100 to 150 m | 147 | 132 m |
| 150 to 200 m | 338 | 169 m |
| 200 to 250 m | 136 | 188 m |
| 250 to 300 m | 68 | 198 m |
| 300 m and more | 28 | 188 m |

With a long class of 225 m and more by estimate, 20 of the 98 reporting ships of 250 m and
more are in it, and 13 shorter ones. This was seen on the seven days of the first check and
then predicted for the eight of the second, where it held: the 27 ships there of 275 m and
more are estimated at a median of 189 m. `check` now prints this table for the days it is
given, and on the eight left-out days the 41 ships of 250 m and more have medians of 199 and
201 m. At San Pedro Bay on 3 July 2019, the four ships that long are estimated at 117 to
211 m. Why the estimate stops there wasn't looked into; that the detector saw few ships this
long in training is a guess. By place it fails too. In the south of the window, where 25 of
the 32 long cargo ships of the first check's days lay, the long cargo ships went from 0 to
8 a day while the tankers there went from 12 to 15 down to 3 and 4, and all reporting ships
of 100 m and more stayed at 10 to 19.

**A length measured from the image does tell the long ships apart.** For this the images of
the 15 days were read again. At each detection the bright shape is measured: the area at
least 10 standard deviations above the sea in the near-infrared band, of it the largest
part at least a quarter as bright as its brightest tenth, along its long axis. How to
measure, the class and the cut were chosen on the seven days of the first check. There 33
of the 37 reporting ships of 260 m and more are cargo ships, while 68 of the 72 tankers of
200 m and more are under 260 m, so the long class is 260 m and more, taken as a measured
270 m and more. It is a class of length, not of kind: on the other eight days 28 of the 38
long ships are cargo ships, 8 are tankers and 2 are passenger ships. Three predictions were then written down for the eight days of the second
check, whose images hadn't been measured:

| Reported length | Ships | Estimated by the detector, median | Measured from the image, median |
| --- | --- | --- | --- |
| 100 to 150 m | 95 | 132 m | 140 m |
| 150 to 200 m | 183 | 172 m | 191 m |
| 200 to 250 m | 70 | 192 m | 234 m |
| 250 to 260 m | 13 | 203 m | 257 m |
| 260 to 300 m | 24 | 216 m | 286 m |
| 300 m and more | 14 | 189 m | 321 m |

- **The measured length is close.** Its median error is 5%, where 8% or less was predicted
  and the detector's estimate has 10%. This held.
- **It finds the long ships.** 34 of the 38 reporting ships of 260 m and more measure 270 m
  and more, and 3 of the 361 shorter ones. Predicted were 75% and more, and 5% or fewer.
  This held.
- **A day's count of long ships is within the margin, but orders the days less well than
  predicted.** The count of detections measuring 270 m and more is within 3 of the
  reporting long ships on seven of the eight days, where six were predicted. Its rank
  correlation with them is 0.63, and 0.7 and more was predicted. This failed.

| Day | Long by measure | Reporting, 260 m and more | of them marked | On a shorter or unknown ship | On no ship |
| --- | --- | --- | --- | --- | --- |
| 13 January 2021 | 3 | 1 | 1 | 1 | 1 |
| 9 March 2021 | 7 | 4 | 4 | 2 | 1 |
| 17 June 2021 | 6 | 7 | 6 | 0 | 0 |
| 25 September 2021 | 9 | 7 | 7 | 2 | 0 |
| 5 October 2021 | 4 | 5 | 3 | 1 | 0 |
| 3 January 2022 | 7 | 5 | 5 | 2 | 0 |
| 13 January 2022 | 6 | 1 | 1 | 0 | 5 |
| 15 October 2022 | 8 | 8 | 7 | 0 | 1 |

Looked at afterwards: all 8 marks on a shorter or unknown ship are ships underway at 9 knots
and more, among them a tug and a service boat. Their wake counts into the length. The 5
marks on no ship on 13 January 2022 lie in that day's gap in the ship reports. These days
have 1 to 8 long ships, so a wake or two changes their order. Over the 15 days the long
count goes from 2, 4 and 1 on the three days of 2019 and 2020 to 11, 8 and 11 on the three
of late 2022, where 1, 1 and 2 and then 11, 8 and 9 reported. That is the rise the port's
reports describe, which the count of all large ships doesn't show. With a rule for wakes
this became a count of its own.

### A count of long ships

`fetch` now measures the shape at every detection and keeps it beside the day's report. For
the 228 passes searched before at both places, it read the near-infrared band and the cloud
map again. `report` counts a day's long ships from them: the shapes of 262 to 420 m with no
wake, each once however many detections lie on it, without fixed places, and with their
middle 210 m or more inside the window, where a whole long ship fits. The lower limit was
270 m at first and moved to 262 m after two checks. After the checks the measure was
[changed in two places](#the-measure-after-the-checks) and every day measured again: the
tables of the checks stand as they were judged, and the two series are by the measure as
it is now.

**The rule for wakes.** A wake is fainter than the hull and trails behind it, so it stays
out of the measured shape but belongs to the bright area around it. A long ship's area may
reach at most 40 m beyond its shape along the shape's axis. On the 15 days with images, of
256 shapes of 200 m and more on ships lying still, 3 reach farther; of 50 on ships at 5
knots and more, 32 do. The upper limit of 420 m leaves out streaks: one of 710 m lay on no
ship. On those 15 days, with the lower limit at 270 m, set against the 75 reporting ships
of 260 m and more:

| | Long shapes | of the 75 marked | On a shorter or unknown ship | On no ship | Rank correlation over the days |
| --- | --- | --- | --- | --- | --- |
| By length alone | 86 | 64 | 16 | 6 | 0.81 |
| With the rule for wakes | 64 | 60 | 4 | 0 | 0.93 |

The rule was built on these days, so that is no test of it. Its price is known: a long ship
underway with a wake isn't counted. This is a count of long ships lying still or moving
slowly, and of a class of length, not a kind of ship.

**On eight cloudier days, with the cut at 270 m, one of four predictions held.** The test
days are the eight that the rule for scattered clouds leaves out and whose ship reports
were kept, so they are cloudier than the days the count uses. The predictions were written
down before their images were measured:

| Day | Long shapes | Reporting, 260 m and more | of them marked | Long shapes on such a ship | On any reporting ship |
| --- | --- | --- | --- | --- | --- |
| 18 January 2021 | 0 | 2 | 0 | 0 | 0 |
| 22 February 2021 | 2 | 1 | 0 | 0 | 1 |
| 8 May 2021 | 0 | 1 | 0 | 0 | 0 |
| 12 July 2021 | 2 | 0 | 0 | 0 | 1 |
| 29 December 2021 | 2 | 7 | 2 | 2 | 2 |
| 7 February 2022 | 5 | 5 | 5 | 5 | 5 |
| 13 April 2022 | 4 | 7 | 4 | 4 | 4 |
| 28 April 2022 | 8 | 10 | 7 | 7 | 8 |

- **The day's number is within the margin.** Within 3 or 25% of the reporting long ships on
  seven of the eight days, where six were predicted. This held.
- **More marks are wrong than predicted.** 5 of the 23 long shapes, 22%, lie on a shorter
  or unknown ship or on none, where 15% or fewer was predicted. This failed.
- **Fewer long ships are marked than predicted.** 18 of 33, 55%, where 70% and more was
  predicted. This failed.
- **The days are ordered less well than predicted.** Rank correlation 0.64, where 0.7 and
  more was predicted. This failed.

Looked at afterwards, the 15 long ships without a mark are of three kinds. Four are
underway at 10 to 17 knots, which the rule leaves out on purpose. Six are ships of 260 to
275 m lying still whose shape measures 260 to 267 m: measured right, and under the cut. The
class starts at 260 m and the cut was at 270 m, so a ship at the class's edge was lost when
its measure was exact. And five lie still but measure 88 to 144 m where they report 288 to
301 m; [why](#why-some-long-ships-measure-short) is looked into further down. Of the 5 other marks, 2 are on no reporting
ship, 2 at ships that report no length, and 1 on a tanker of 228 m at 10 knots whose wake
is as bright as its hull. The measured length itself holds on these days: the reporting
ships of 250 to 300 m measure a median of 265 m and those of 300 m and more 318 m, where
the detector estimates 199 and 201 m.

**With the cut at 262 m, all four held on eight fresh days.** The cut was set again on all
23 days with ship reports. At 262 m, 86 of their 108 reporting long ships are marked and 14
of 100 long shapes lie off one; at 270 m, 78 are marked and 9 of 87 lie off one; at 260 m
and under, the marks on ships of some 250 m rise fast. With every day seen, that is no
test. So eight more days were picked from the 38 counted days without ship reports, by the
long count alone, spread evenly from the lowest to the highest, and their daily files were
downloaded. Written down before the days were picked: the four predictions again, with 20%
for the wrong marks, and that the tool's cut moves to 262 m only if the second and the
third hold.

| Day | Long shapes, 262 m | Reporting, 260 m and more | of them marked | Long shapes on such a ship | On any reporting ship |
| --- | --- | --- | --- | --- | --- |
| 6 September 2019 | 1 | 0 | 0 | 0 | 1 |
| 24 January 2020 | 3 | 3 | 2 | 2 | 3 |
| 15 September 2020 | 2 | 0 | 0 | 0 | 2 |
| 3 January 2021 | 1 | 1 | 1 | 1 | 1 |
| 6 August 2021 | 4 | 5 | 4 | 4 | 4 |
| 14 November 2021 | 7 | 8 | 7 | 7 | 7 |
| 8 April 2022 | 12 | 10 | 10 | 10 | 12 |
| 26 August 2022 | 9 | 10 | 9 | 9 | 9 |

- **The day's number is within the margin** on all eight days, at most 2 off. Six were
  predicted. This held.
- **Wrong marks:** 6 of the 39 long shapes, 15%, lie on a shorter or unknown ship, none on
  no ship. 20% or fewer was predicted. This held.
- **Long ships marked:** 33 of 37, 89%. 70% and more was predicted. This held.
- **Order of the days:** rank correlation 0.94. 0.7 and more was predicted. This held.

Looked at afterwards: these are days the count uses, less cloudy than those of the check
before, and at 270 m they would have passed as well, with 28 of the 37 marked and 3 of 31
long shapes off a long ship. So the new cut marks five more long ships here for three more
wrong marks, and what failed before was mostly the cloudier days. On those, seen now and so
no test, 262 m marks 22 of the 33 where 270 m marked 18, with 6 of 28 shapes off a long
ship. Of the 6 wrong marks on the fresh days, 2 are on ships lying still that report no
length, 1 on a tanker of 256 m, 2 on tankers at 10 knots and 1 beside a tug. Of the 4 long
ships not marked, 2 are underway with a wake and 2 lie still and measure short. A
by-product nobody predicted: on these eight days the count of all large ships is within
25% or 5 of the reporting ships of 100 m and more on five, and above it on three of the
four earliest, where 46 to 55 of its 50 to 58 detections lie on a reporting ship of some
length.

**Off Galveston the series shows the rise, though not in the months predicted.** The usual
range is set on the long counts of the 19 counted days to the end of 2020, a period chosen
knowing the 15 days: a median of 2 long ships, and a month with two or more counted days
unusual above 7. Predicted for the days the count uses, with the cut then at 270 m: no
month before July 2021 is unusual, and at least one from July to November 2022 is. The
first held and the second failed, and at 262 m it is the same: August and September 2022
have one counted day each, with 9 and 10, and October's three have 10, 6 and 6. Median long
ships of each month by the measure as it is now, with its counted days in brackets, unusual
months in bold:

| Month | 2019 | 2020 | 2021 | 2022 |
| --- | --- | --- | --- | --- |
| January |  | 4 (3) | 1 (2) | 2.5 (2) |
| February |  |  | 1 (1) |  |
| March |  |  | 3 (3) | **11** (3) |
| April |  | 4.5 (2) |  | **11.5** (2) |
| May |  |  |  |  |
| June |  |  |  |  |
| July |  |  |  |  |
| August | 4 (1) |  | 4 (1) | 9 (1) |
| September | 1.5 (2) | 3 (2) | 5 (1) | 10 (1) |
| October |  | 1 (1) | 4.5 (2) | 6 (3) |
| November | 2 (3) | 2 (1) | 6.5 (2) |  |
| December | 1 (1) | 2 (3) |  | **9** (2) |

May to July have no counted day: their passes are in sun glint. Every counted day to the
end of 2020 has 1 to 6 long ships, and every one from 14 March to 10 October 2022 has 8 to
12. The port's reports give 15 container ships at anchor at the
end of March 2022, 28 on 5 September and 8 by 19 December. The counted days nearest to 5
September, 26 August and 30 September, have 9 and 10, so the count shows the rise and not
that peak. With every searched day counted (`--cloud-km2 0 --glint-deg 0`), a second
reading named beforehand, both predictions hold: no month before 2022 is unusual, and March, April, May, July, August,
September, October and December 2022 are, September with a median of 12. That reading uses
the cloudier days, on which two thirds of the long ships were marked at best.

**At San Pedro Bay the long ships show the queue, as predicted.** Three predictions were
written down before any shape there was measured, for the rule as it then stood, with the
count's own usual year: no month from July 2019 to October 2020 is unusual; of the ten
months unusual by the count of all large ships, eight or more are unusual by the long
ships; and the months' medians of the two follow each other with a rank correlation of 0.8
and more. All three held, at 270 m and at 262 m: no early month is unusual, all ten are,
and the rank correlation over the 25 months with two counted days is 0.89, and 0.93 at
262 m. That was judged before the rule for sun glint. By it the usual year has 2 to 6 long
ships a day with a median of 4, and a month was unusual above 9, as before. By the limit
[as it is now](#a-usual-range-that-doesnt-turn-on-a-few-days) it is above 10, which
changes no month. By the measure and the rules as they are now:

| Month | 2019 | 2020 | 2021 | 2022 |
| --- | --- | --- | --- | --- |
| January |  | 6 (1) | 39 (1) | 6.5 (2) |
| February |  | 3 (1) | **32** (4) | 9 (2) |
| March |  |  | **29** (4) | 6 (2) |
| April |  |  | 27 (1) | 9 (4) |
| May |  |  |  |  |
| June |  |  |  |  |
| July |  |  |  |  |
| August |  | 5 (2) | 32 (1) | 5 (3) |
| September | 4 (3) | 5.5 (2) | **30** (3) | 5 (3) |
| October | 4 (3) | 5 (1) | **29.5** (2) | 9 (1) |
| November | 6 (1) | **13** (5) | **25** (2) | 4 (1) |
| December | 3 (2) | **20** (3) | 10 (1) |  |

Seven months are unusual, where eleven were before the rule for sun glint: April, May, June
and August 2021 no longer have two counted days. November 2020 is unusual, with 14, 10, 3,
13 and 17 on its five days. No month of 2022 is, where the count of all large ships marks
two. The highest day is 17 February 2021 with 40, the six days from late August to October
2021 have 25 to 34, and every day from 19 December 2021 on has 10 or fewer. The Marine Exchange counted container ships of any length, 40 at anchor in
February 2021, and the long shapes are ships of any kind, so the two still can't be set
against each other ship for ship.

**Checked against ship reports on eight days, all four predictions held.** The days were
picked from the counted days without ship reports by the long count alone, spread evenly
from the lowest to the highest, and their daily files of ship reports downloaded. The four
predictions of the checks off Galveston were written down before the days were picked:
six of the eight days within the margin, at most 20% wrong marks, 70% of the long ships
marked and a rank correlation of 0.8.

| Day | Long shapes | Reporting, 260 m and more | of them marked | Long shapes on such a ship | On any reporting ship |
| --- | --- | --- | --- | --- | --- |
| 15 December 2019 | 4 | 4 | 4 | 4 | 4 |
| 17 February 2021 | 40 | 32 | 32 | 32 | 40 |
| 28 May 2021 | 20 | 22 | 19 | 19 | 20 |
| 12 June 2021 | 10 | 14 | 9 | 9 | 10 |
| 24 November 2021 | 28 | 29 | 27 | 27 | 28 |
| 7 July 2022 | 0 | 2 | 0 | 0 | 0 |
| 6 August 2022 | 5 | 6 | 5 | 5 | 5 |
| 20 September 2022 | 6 | 6 | 6 | 6 | 6 |

- **The day's number is within the margin** on seven of the eight days; 12 June 2021 has 10
  for 14. This held.
- **Wrong marks:** 11 of the 113 long shapes, 10%, lie on a shorter or unknown ship, none
  on no ship. This held.
- **Long ships marked:** 102 of 115, 89%. This held.
- **Order of the days:** rank correlation 0.99. This held.

So the queue of long ships in the count is a queue in the ship reports: 32 reporting ships
of 260 m and more on 17 February 2021 and 29 on 24 November, against 4 in December 2019
and 2 to 6 in the summer of 2022. Looked at afterwards: of the 11 wrong marks, 7 lie on
ships at rest on 17 February 2021 that report no length in any of the files, with shapes
of 340 to 412 m, 2 on ships of 259 m, 1 on a vessel of unknown length and 1 beside a tug.
Of the 13 long ships not marked, 4 have a long shape but a detection under the threshold,
5 measure short ([why](#why-some-long-ships-measure-short) is next), 2 of 260 and 262 m measure 257 and
260 m, 1 cruise ship at rest has bright water beside it and counts as a wake, and 1 is
underway with no detection. The count of all large ships, which nobody predicted here, is
within 25% or 5 of the reporting ships of 100 m and more on all eight days, with a rank
correlation of 0.98. On 3 July 2019, the day checked before, 2 long shapes lie on 2 of
the 3 reporting ships of 260 m and more.

#### Why some long ships measure short

Looked at after the checks, so none of it is a test. On the 31 days off Galveston with
ship reports, 125 reporting ships of 260 m and more lie still on the clear open sea, and
their shape measures a median of 1.02 times the reported length, half of them between 1.00
and 1.03. Eleven measure under three quarters of it. The guess was thin cloud. The image
windows of these ship-days were read again and looked at, and it is mostly something else:

- **Seven are reports that don't fit the ship.** One name reporting 288 m is there on five
  days from December 2020 to April 2022, a day without any cloud among them, and measures
  141 to 152 m on four. In the image the ship at its place is about 150 m long. Two more
  names, reporting 299 and 291 m, measure 108 and 187 m on a clear sea, and the ships in
  the image are that long. In the files of all US waters downloaded for San Pedro Bay's check,
  the three names lie moored in the Hudson off Yonkers, in the Arthur Kill and at
  Jacksonville, and one is far up the Houston Ship Channel within a day of lying off
  Galveston: unlikely places for ships of 290 m that report 14 to 18 m of draft. So the
  size in these reports is most likely not the size of the ship sending them. Why isn't
  known.
- **Two lie across the window's edge,** and the shape is what is inside: 130 m of 334 and
  95 m of 301. One of them measures 350 m a year before, whole inside the window.
- **Two are cloud:** one hull half under a thick cloud, and one bright and whole that the
  cloud map calls cloud, so it has no detection.

Cloud is the cause in two of the eleven. Haze shows once more: on its haziest day the ship
reporting 288 m, about 150 m in the image, measures 88 m. For the checks above this means
the reports were wrong more often than the measure: four of the five ships measuring short
on the cloudy days are these reports and one is the edge. Without the three names, 22 of 29
long ships are marked on the cloudy days at 262 m and 33 of 36 on the fresh days. Nobody
predicted these numbers, so they are no result.

At San Pedro Bay it is the sea. Five long ships of its check measure 46 to 241 m,
and in the image all five hulls are whole. Four lie on a sea with bright streaks, of sun
glint or of waves, where the near infrared has a spread of 99 to 127 units; off Galveston
it is 7 to 27 on the clear days looked at and 30 to 78 on the hazy ones. A shape is what
stands 10 of these spreads over the sea, and the decks of three tankers and a cargo ship
stand 5 to 10 over it, with patches above. The fifth lies on a winter sea so dark that it reads as 1 with no
spread at all, beside a seam of two image tiles, and its measured part ends in a straight
line at a border of the blocks the spread is taken on. Two hypotheses came of this: that
the spread jumps at that border, and that the sea's spread tells where the measure fails.
Both were looked into next.

#### The measure after the checks

Two of these findings are faults of the measure, and both are mended. All 228 searched
days were measured again.

- **A hull is measured by its brightness above the sea, not in spreads of the sea.** The
  measured part of a bright area is what is a quarter as bright as the area's brightest
  tenth, and that was reckoned in spreads. The spread is taken on blocks of 100 m. Under
  the ship at the tile seam it is 0 west of one block border and 4 to 7 east of it, so the
  same hull stood several times fewer spreads over the sea on one side, and the part ended
  there: the hypothesis held. Reckoned above the sea, the ship measures 340 m where it
  reports 335 m; it measured 241 m.
- **A long ship counts where a whole one fits:** with its middle 210 m or more inside the
  window, half the longest length. Reporting ships are compared the same way. A hull across
  the edge can't be measured, and it used to count as a long ship missed.

What this does to the numbers, on days seen before, so none of it is a test: 2,954 of the
21,091 shapes at detections change, 22 become long, 10 no longer are, and 13 long shapes
at the edge drop out. The long count changes on 20 of the 130 counted days, by one each.
The usual medians, the limits and the unusual months stay the same at both places. The
three checks, repeated from the ship reports kept of their days:

| Check | Long shapes, before | now | Reporting, 260 m and more, before | now | of them marked, before | now |
| --- | --- | --- | --- | --- | --- | --- |
| Off Galveston, eight cloudier days, at 262 m | 28 | 27 | 33 | 32 | 22 | 22 |
| Off Galveston, eight fresh days | 39 | 40 | 37 | 37 | 33 | 33 |
| San Pedro Bay, eight days | 113 | 114 | 115 | 115 | 102 | 103 |

A fault of the tool turned up on the way. A check takes the length of a ship that reports
none from another day's file, and `check --kept`, which repeats a check from the kept
reports, didn't keep those lengths. So San Pedro Bay's check in the dataset had two
reporting long ships fewer, 113 with 100 marked, than the check itself. The tool keeps
them now, and the dataset has the check as it was made.

#### The sea's spread tells where the measure fails

The second hypothesis was put as two predictions before the spread of any whole day was
known. Not blind: the spread at the 14 ships looked at above was known, 13 of them
picked for measuring short. `fetch` now keeps the spread under each shape and the day's
median over the clear open sea. The days are the 41 with kept ship reports at both places,
with every searched day counted. The ships are the 229 that report 260 m and more, lie
still on the clear open sea 210 m inside the window, and aren't the three names whose
reports don't fit. 16 of them have no long shape within 200 m.

- **Days:** on the 22 days with four such ships or more, the share not marked follows the
  day's spread with a rank correlation of 0.64, and the day's small clouds per km² with
  0.52. Predicted: 0.3 or more, and higher than for the clouds. This held. By place, which
  nobody predicted, it is 0.67 against 0.63 off Galveston and 0.63 against 0.71 on the
  seven days at San Pedro Bay.
- **Ships:** of the fifth of the ships with the highest spread at their place, 61 to 144
  units, 12 of 45 are not marked, 27%. Of the other 184, 4 are not, 2%. Predicted: at
  least twice the share. This held.

So 12 of the 16 ships missed lie where the sea's spread is over 60 units, and 4 of those
12 are the ships whose spread was known beforehand. This is a sign, not yet a rule: a rule
has to be built on these days and then checked on days it wasn't built on.

#### A rule on the spread fails on fresh days

The rule was built on those 41 days. On the days with a spread up to 29 units, 2 of 156
ships are not marked; on those from 43 units, 14 of 73; and no day with such a ship lies
between. So a day with a spread over 36 units would be a rough day, and its long ships
would not be counted. The check was on days without ship reports so far, among those the
cloud rule counts: at each place the two rough days and the two others with the most long
shapes, picked from the images' numbers alone. Written down before their reports were read:
on the calm days at least 95% of the ships are marked; on the rough days at least 10% are
not, three times the calm days' share; and on three of the four calm days the long count is
within 3 or 15% of the reporting long ships.

Two of the eight files have a gap when the satellite passed, 1 August 2021 at San Pedro Bay
(rough) and 18 April 2022 off Galveston (calm). They are left out, with no day in their
place.

| Day | Place | Spread | Ships | Not marked | Long count | Reporting, 260 m and more, by `check` |
| --- | --- | --- | --- | --- | --- | --- |
| 18 May 2022 | Galveston | 44, rough | 9 | 1 | 8 | 9 |
| 13 April 2020 | Galveston | 40, rough | 4 | 0 | 6 | 5 |
| 3 May 2021 | San Pedro Bay | 63, rough | 25 | 1 | 25 | 25 |
| 19 March 2022 | Galveston | 9 | 11 | 0 | 11 | 11 |
| 28 January 2021 | San Pedro Bay | 1 | 37 | 1 | 39 | 30 |
| 12 February 2021 | San Pedro Bay | 15 | 34 | 2 | 36 | 25 |

- **Calm days:** 3 of 82 ships are not marked, so 96% are. This held.
- **Rough days:** 2 of 38 are not marked, 5%. **This failed:** it is neither 10% nor three
  times the calm days' 4%.
- **The long count on calm days** is within the margin on one of the three. This failed too.

So no rule on the spread goes into the tool, and the long count is as it was. The sign on
the first 41 days stands as what it was, a correlation on days seen. Looked at afterwards,
so none of this is tested:

- Of the five ships not marked, two report exactly 260 m and measure 257 and 260 m, just
  under the shortest long shape of 262 m. One, on a rough day, measures 116 m of its 293 m
  where the sea's spread is 48 units. One measures 224 m of 264 m on the calmest day. The
  fifth has its length from another place's file and wasn't looked at.
- The long counts of 39 and 36 at San Pedro Bay stand against too few reporting ships, not
  too many shapes. In early 2021 many reports there carry no length. Ten more ships on each
  day report 260 m and more on another checked day, and the long shapes that lie on no ship
  known as long lie on ships of unknown length, but for one.
- The first days' misses at a high spread were mostly at San Pedro Bay on days near 100
  units. The fresh rough days have 40 to 63: the roughest picked was the day lost to the
  gap, and picking by the most long shapes favors days on which the measure worked. Days
  over 90 units were not checked, and a limit there would be a new claim.

The check had a fault that this turned up. It took a day whose file has no report within
15 minutes of the pass, if ships reported within two hours of it, and placed them from
those reports. It leaves such a day out now. None of the days checked before is one.


```sh
$S fetch 2019-07-01 2022-12-31 --bbox -94.80 29.05 -94.45 29.35 --out data/sentinel2/counts/galveston
$S report data/sentinel2/counts/galveston --usual 2019-07-01 2022-12-31 --low --days \
    --usual-long 2019-07-01 2020-12-31     # the long ships have a usual period of their own
$S check data/sentinel2/counts/galveston                      # the days to check
$S check data/sentinel2/counts/galveston data/ais/AIS_*.zip   # against their daily files
# Days the rules leave out, counted as before the rules:
$S check data/sentinel2/counts/galveston data/ais/left_out/AIS_*.zip --cloud-km2 0 --glint-deg 0
# The long ships of the days checked before, from the ship reports kept of them:
$S check data/sentinel2/counts/galveston --kept --cloud-km2 0 --glint-deg 0
$S check data/sentinel2/counts/san_pedro_bay data/ais/san_pedro_bay/AIS_*.zip
# A day checked before the rule for sun glint that is in glint needs --glint-deg 0 as well.
```

### Where nothing checks it: the south end of the Suez Canal

Both places so far are US waters, where free ship reports check the count. Does it show a
known change where there are none, far from the seas the detector learned and was checked
in? The Ever Given blocked the Suez Canal from 23 to 29 March 2021, and ships going north
waited at anchor at its south end. The window is 31 × 36 km of Suez Bay and the head of the
Gulf of Suez with 706 km² of open sea, picked from the map, and the period October 2020 to
September 2021: 72 passes, one every five days, 3.2 GB read. Detector, count and rules are
those of the other two places, and the usual range is set on the counted days before
20 March.

Written down before an image was read: the counts of 24 and 29 March are above the limit;
29 March is the highest of the series; 8 and 13 April are under the limit again, as the
canal authority called the backlog cleared on 3 April; at most two other days are above
it; and 29 March has the most long ships. A day the rules don't count tests nothing.

Of the 72 passes, 56 were searched and, by the rules of the time, 33 counted. The cloud map
has clouds over half the open sea on 24 March, and the scattered-cloud rule leaves out 3
and 13 April. The usual median was 27 large ships a day, the limit 42.6; for long ships 3
and 8. The predictions were judged on these figures:

| | Count | Long ships |
| --- | --- | --- |
| The 22 usual days, October to mid-March | 22 to 52, median 27 | 1 to 11, median 3 |
| **29 March 2021** | **124** | **35** |
| 8 April | 51 | 6 |
| The 9 counted days after it | 24 to 35 | 1 to 9 |

- **29 March is above the limit and the highest day by far**, in the count and in the long
  ships. These held. It is the one day of the blockage the rules count, taken on the
  morning of the day the ship came free.
- **8 April is not under the limit.** This failed. 13 April and 24 March test nothing.
- **Two other days are above the limit**, 8 January 2021 with 52 and 8 April, so that held
  at its edge. The image of 8 January was read again and looked at: its marks lie on ships,
  19 of 19 in the 10 × 10 km looked at. It was a busier day, and why isn't known.

The [rule for sun glint](#a-rule-for-sun-glint), made later, leaves out every searched day
from 8 April to 31 August: 26 days are counted now, the usual median is 26 and the limit
41.6, 8 January has 51 and 29 March its 124 and 35. 8 April is no longer a counted day,
with a glint angle of 24.98° against a limit of 25°. Its prediction failed by the rules it
was made under, and that stands: the rule is no way out of it. The three counted days
after the summer, in late September, have 29 to 35.

Looked at afterwards, so not tested. With every searched day counted, by neither rule, the
queue is seen to shrink: 124 on 29 March, 100 on 3 April, 51 on 8 April, 29 on 13 April and 25 on 18 April.
The prediction for 8 April took the canal authority's date for the end of it. Ships kept
arriving behind the cleared backlog: Leth Agencies, a shipping agent there, still had 105
ships at anchor on 7 April, twice the usual, 50 of them on the Red Sea side, and gives
about 27 ships going north on a usual day
([FreightWaves, 8 April 2021](https://www.freightwaves.com/news/suez-canal-still-not-back-to-normal-but-its-getting-closer)).
On 28 March it had 171 waiting south of the Ever Given, in a line that reached as far as
100 km down the gulf by the next day
([NASA Earth Observatory](https://science.nasa.gov/earth/earth-observatory/traffic-jam-on-the-suez-canal-148114)),
about three times the window's length. So the count's 27, 124 and 51 stand beside 27, 171 and 50
published, of which the count can only have the part inside the window. The image of
29 March was read again and looked at: in the 10 × 10 km with the most marks, all 47 lie on
a ship, the long marks on the larger ones, and one small ship has no mark.

What this doesn't show:

- **A check of the marks.** No ship reports were read here. The published numbers count
  all waiting ships of any size, down a longer stretch of the gulf, and the count takes
  detections estimated at 100 m and more in the window. That they come out close is partly
  chance.
- **One day.** The result stands on a single pass. A cloud map with clouds over half the
  sea took the other pass of the blockage.
- **Summer.** From 8 April to 31 August no day is counted: the 21 searched days have glint
  angles of 12° to 25°. Before the rule for sun glint, the rule on scattered clouds left out
  the days from May to July, for a sea it wasn't made for. The cloud map has 140 to 6,087
  small clouds over the sea on them, and with every searched day counted they have 8 to 21
  large detections. Three of these days were read again and looked at, 8 May, 7 June and
  22 July. No cloud is to be seen on them. The sea is in sun glint, 5 to 14 times as bright
  in red as on 8 January, silver with dark calm patches, and the cloud map takes parts of
  it, the bright shallows and wakes for clouds. A check written down before it was
  computed, that a day's marks fall further behind the usual days' where the sea is
  brighter, held on one of the three days (8 May: 9% of the usual on the brighter sea, 39%
  on the darker), not on 22 July (52% and 60%), and on 7 June the whole sea is bright.
- **How many ships a glint day misses, by eye on one day.** On 22 July every ship in the
  window was labeled by eye, on 18 true-color tiles without the detector's marks, and a
  script set the labels against the detections. Written down beforehand: at least 24 ships
  of 100 m and more by eye, one and a half times the day's count of 16, and under half of
  those on the glint-bright sea counted. **Both failed.** 30 ships are seen on the open
  sea, 21 of them large by eye. Of the 21, 14 are counted, 3 are found and estimated at 91
  to 99.8 m, 3 have a score under the threshold and 1 has no detection. On the brighter sea
  7 of 9 are counted, on the darker 7 of 12. All 16 marks of the count lie on a ship: 14 on
  ships large by eye, 1 on a ship put at 90 m and 1 on a ship of some 65 m with a wake. So
  the day's 16 is under the usual 26 for two reasons of about the same size: fewer large
  ships lay there, and a third of them aren't counted, about what the ship reports give
  for [glint days in US waters](#a-rule-for-sun-glint). A first look at 10 × 10 km at the
  canal's mouth had 5 of about 15 ships counted, small ones among them, and made the day
  look worse than the whole window is. Nobody else checked the labels, the lengths are
  good to a pixel or two, so a ship put at 90 or 110 m can be on either side of the class,
  and on glint an eye misses ships too.

```sh
$S fetch 2020-10-01 2021-09-30 --bbox 32.40 29.62 32.72 29.94 --out data/sentinel2/counts/suez
$S report data/sentinel2/counts/suez --usual 2020-10-01 2021-03-19 --days
$S dataset data/sentinel2/counts/san_pedro_bay data/sentinel2/counts/galveston \
    data/sentinel2/counts/suez    # to publish
```

### A rule for sun glint

Where the satellite looks near the sun's mirror image on the water, the sea is bright and
streaked. The summer days at Suez are like that, and so is the sea under the long ships
that measure short at San Pedro Bay. A rule on the sea's spread in the image failed on
fresh days. This one takes the geometry alone. The glint angle of a pass is the angle
between the satellite's view of the window's middle and the sun's mirror image on a flat
sea there, from the sun's and the view's angles in the image's metadata, so it is known
before an image is read. A pass under 25° is called in glint, a limit set beforehand and
not from these days. Over the 560 passes the angle runs from 18.6° to 59.3° at San Pedro
Bay, 21.5° to 57.5° off Galveston and 12.2° to 54.0° at Suez.

**On the days seen before, three predictions held.** They were written down before any
angle was computed, for the 47 days with kept ship reports at the two US places:

- **Long ships.** On the 12 days under 25°, 14 of the 88 reporting long ships lying still
  have no long shape, 16%. On the 35 other days 7 of 261 have none, 3%. Predicted: at least
  10%, and three times the share of the other days.
- **The rough days.** The four checked days at San Pedro Bay with a sea's spread over 90
  units are all under 25°, at 18.7° to 19.8°.
- **Suez.** Over its 56 searched days the cloud map's small clouds rise as the angle falls,
  with a rank correlation of −0.73, where −0.6 or stronger was predicted, and every
  searched day from May to July is under 25°, at 12.2° to 15.9°.

Not predicted: of the reporting ships of 100 m and more, 274 of 338 are counted on the
days under 25°, 81%, and 1,372 of 1,422 on the others, 96%. Angle and spread are nearly
one variable over these days, with a rank correlation of −0.81, and the angle orders the
days by their misses no better than the spread does.

**On seven fresh days, both predictions held.** The rule: a pass under 25° is left out of
both counts. Eight searched days without ship reports were picked by their angle alone,
at San Pedro Bay the four lowest and the two nearest 22.5°, off Galveston the two nearest
22.5°, and their daily files downloaded, 2.5 GB. Every searched day was counted, whatever
its clouds. Written down before the files were read: at least 10% of the reporting long
ships lying still have no long shape; under 90% of the reporting ships of 100 m and more
are counted; and the rule goes into the tool for both counts only if both hold. The file
of 2 July 2022 at San Pedro Bay has a gap when the satellite passed, and the day is left
out with none in its place.

| Day | Place | Glint angle | Reporting, 260 m and more, lying still | of them without a long shape | Reporting, 100 m and more | of them counted |
| --- | --- | --- | --- | --- | --- | --- |
| 7 June 2020 | San Pedro Bay | 18.6° | 7 | 4 | 18 | 8 |
| 17 June 2022 | San Pedro Bay | 18.6° | 5 | 3 | 22 | 14 |
| 22 June 2021 | San Pedro Bay | 18.9° | 14 | 0 | 38 | 38 |
| 8 May 2020 | San Pedro Bay | 21.9° | 7 | 2 | 22 | 17 |
| 27 July 2022 | San Pedro Bay | 22.4° | 2 | 1 | 16 | 10 |
| 18 May 2020 | Galveston | 22.3° | 1 | 0 | 41 | 37 |
| 27 June 2021 | Galveston | 22.3° | 5 | 3 | 40 | 22 |

- **Long ships:** 13 of 41 have no long shape, 32%. This held.
- **Large ships:** 146 of 197 are counted, 74%. This held.

By the angle, which nobody predicted: under 20°, 7 of 26 long ships have no long shape and
60 of 78 large ships are counted; from 20° to 25°, 6 of 15 and 86 of 119. So the tool has
the rule now. `fetch` keeps each searched pass's angle, and read the metadata again for the
284 passes searched before. `report` and `check` leave the days in glint out, and
`--glint-deg` sets another limit or, with 0, none.

| Place | Searched | In glint | of them left out before, for scattered clouds | Counted before | Counted now |
| --- | --- | --- | --- | --- | --- |
| San Pedro Bay | 127 | 28, from 28 April to 6 August | 10 | 79 | 61 |
| Galveston | 101 | 20, from 8 May to 27 July | 14 | 51 | 45 |
| Suez | 56 | 21, from 8 April to 31 August | 14 | 33 | 26 |

**On eight more days, the limit held from both sides.** No limit but 25° had been tried.
Off Galveston eight checked days lie from 25° to 35°, with 252 of 268 large ships counted
at 25° to 30° and 143 of 144 above that; at San Pedro Bay none did. So eight days were
picked there by their angle alone, among the searched days that the rule for clouds counts
and that had no ship reports yet: the four lowest at 25° and more, the two nearest 32.5°
and the two nearest under 25°. Their daily files are 2.4 GB. Written down before they were
read: at least 90% of the reporting ships of 100 m and more are counted on the four days
just over the limit, and on the two near 32.5°; under 90% on the two under the limit; and
at 25° and more at most 10% of the reporting long ships lying still have no long shape.
If the first, second and fourth held, the limit would stay.

| Day | Glint angle | Reporting, 100 m and more | of them counted | Reporting, 260 m and more, lying still | of them without a long shape |
| --- | --- | --- | --- | --- | --- |
| 3 May 2020 | 23.3° | 23 | 21 | 6 | 0 |
| 28 April 2021 | 24.6° | 34 | 28 | 17 | 6 |
| 11 August 2022 | 25.1° | 12 | 12 | 4 | 0 |
| 11 August 2020 | 25.3° | 9 | 9 | 3 | 0 |
| 23 April 2022 | 26.1° | 23 | 22 | 7 | 0 |
| 16 August 2020 | 26.2° | 14 | 11 | 5 | 1 |
| 10 September 2021 | 32.8° | 60 | 58 | 35 | 2 |
| 11 September 2019 | 32.9° | 14 | 14 | 4 | 0 |

- **Just over the limit:** 54 of 58 are counted, 93%. This held.
- **Near 32.5°:** 72 of 74, 97%. This held.
- **Under the limit:** 49 of 57, 86%. This held.
- **Long ships at 25° and more:** 3 of 58 have no long shape, 5%. This held. Under the
  limit it is 6 of 23. One more ship on 11 August 2020 reports no length that day and
  260 m and more on another checked day; with it, it is 4 of 59.

So the limit stays. The numbers are small: the first prediction stands on 58 ships and
would have failed with two more of them missed, and under the limit one of the two days
counts 21 of 23.

Looked at afterwards, so none of it is a test:

- **The detector answers at these ships and scores them low.** Of the 50 large ships not
  counted on the seven days, by a reckoning one ship off the check's, 38 have a detection
  within 200 m that scores under the threshold, 9 have one over it that is estimated at
  under 100 m, and 3 have none. 45 of the 50 lie still.
- **Not every day in glint is a bad one.** On 22 June 2021, at 18.9°, all 38 large ships
  are counted and all 14 long ones marked. The angle says the sun's mirror image is near.
  How bright the sea is there also depends on the wind, most likely; that wasn't tested.
- **It fits two days that were puzzling off Galveston.** 17 June 2021, where 11 of 41
  reporting ships weren't counted and thin cloud was the guess, is at 21.8°. 8 May 2021,
  with 19 ships not counted under a cloud map that shows no cloud, is at 23.8°.
- **At Suez, by eye,** 14 of the 21 large ships seen on 22 July 2021, at 15.2°, are
  [counted](#where-nothing-checks-it-the-south-end-of-the-suez-canal).

What this doesn't show:

- **Glint or summer.** At one place the angle follows the calendar: under 25° is late
  April to August. Whatever else comes with summer there can't be told from glint by these
  days. The three places lie differently under the satellite's track, and that is all the
  spread there is.
- **Whether another limit would be better.** 25° was set beforehand and held from both
  sides, on eight days at one place. That gives no reason to move it, and can't tell 25°
  from 24° or 26°. At Suez
  the six days of August 2021, at 17° to 24°, have 22 to 35 large detections with every
  searched day counted, about a usual day's, and nothing checks them. One day at Suez is
  0.02° under the limit.
- **One angle for a window.** It is taken at the window's middle. How much it changes
  across 30 km wasn't looked at.
- **A price.** The rule takes every pass of May, June and July at all three places, good
  days among them, and at San Pedro Bay four of the 15 days the usual range stood on. A
  detector that had learned such seas might not need it. The Danish windows it learned
  from lie far to the north; their angles weren't computed. One try at that is
  [below](#training-on-seas-in-glint).

### Training on seas in glint

Would a detector that had seen such seas count the ships there? One try says: somewhat,
and not reliably enough to change anything. The detector was trained again on its 23
Danish windows and ten more in glint, off Sabine Pass, Lake Charles, Savannah and
Charleston on four of the days whose ship reports were at hand, at 11° to 21°. They were
labeled by the Danish rules, with nothing changed: 132 ships next to the Danish 853, and
121 reporting ships with no bright spot, which count neither as ship nor as sea. There
were three runs, which differ only in their random start, each with its threshold from
the four Danish validation windows, as before. The test is the seven fresh days of the
rule's check, where the kept detector counts 146 of 197 large ships, and four days out of
glint at the same two places.

Written down before the download: each run counts at least 5 points more of the large
ships on the glint days; its detections on no reporting ship there are at most 1.5 times
the kept detector's; out of glint it is within 3 points, and on the Danish validation
windows within 3% of the ships found at 40 detections per 1,000 km². Only if all of it
held would the new detector take the kept one's place.

| | Kept | Run 1 | Run 2 | Run 3 |
| --- | --- | --- | --- | --- |
| Glint days: large ships counted, of 197 | 146, 74.1% | 155, 78.7% | 156, 79.2% | 167, 84.8% |
| Glint days: detections on no reporting ship | 29 | 14 | 15 | 15 |
| Other days: large ships counted, of 233 | 224, 96.1% | 223, 95.7% | 223, 95.7% | 222, 95.3% |
| Other days: detections on no reporting ship | 8 | 7 | 5 | 6 |
| Danish validation: found at 40 per 1,000 km², of 93 | 86.0% | 82.0% | 82.7% | 85.4% |

- **More ships are counted, but not by 5 points in every run.** The gain is 4.6, 5.1 and
  10.7 points. One run misses the mark by one ship, so the first prediction failed.
- **Fewer detections on no reporting ship,** about half. That held.
- **Out of glint nothing is lost,** at most 0.8 points. On the Danish validation windows
  two runs find 4.7% and 3.8% fewer ships at the same number of other detections, so the
  third prediction failed too. With 93 ships there, that is four and three ships.

So nothing changes: the kept detector stays, and so does the rule. None of the three
networks is published.

Looked at afterwards:

- **Most of the gain is one day.** Off Galveston on 27 June 2021 the kept detector counts
  22 of 40 large ships and has 21 detections on no reporting ship; the three runs count
  32, 31 and 32 and have 2, 2 and 3. On the other six days the kept detector counts 124
  of 157 and the runs 123, 125 and 135, with 12, 13 and 12 detections on no reporting
  ship to its 8.
- **The runs differ as much as they gain.** On the five days at San Pedro Bay the kept
  detector counts 87 of 116 and the runs 86, 86 and 98. From the random start alone the
  count moves by 12 ships.

What this doesn't show:

- **Ten windows are few,** and all are from the US Gulf and southeast coasts. More days
  need more ship reports; the labels come from them.
- **The test days aren't far from the training days.** They are other places, but four of
  the seven test days are days a training window was taken on, and Sabine Pass is about
  100 km from Galveston.
- **Three more ships.** A window off Honolulu was meant as a place far from both coasts.
  On its five days three large ships report on the clear open sea; the runs count one, one
  and two of them, and the kept detector none.
- **Nobody checked these labels by eye.**

**Eight more glint days.** Whether the gain is more than that one day was then asked of
eight fresh days, with nothing trained: all three days at Galveston under 25° that the
cloud rule counts and had no ship reports read, and the five at San Pedro Bay with the
smallest angles, 19.6° to 21.9° in all. None is a day a training window was taken on.
Written down before the download: each run again counts at least 5 points more of the
large ships than the kept detector; its detections on no reporting ship are at most 1.5
times the kept detector's; and the kept detector counts under 90%.

| | Kept | Run 1 | Run 2 | Run 3 |
| --- | --- | --- | --- | --- |
| Large ships counted, of 250 | 210, 84.0% | 215, 86.0% | 205, 82.0% | 225, 90.0% |
| Detections on no reporting ship | 12 | 15 | 20 | 23 |
| San Pedro Bay, five days: counted, of 108 | 94 | 93 | 86 | 94 |
| Galveston, three days: counted, of 142 | 116 | 122 | 119 | 131 |

- **The gain isn't there.** One run gains 6 points, one 2 and one loses 2. The first
  prediction failed.
- **More detections on no reporting ship this time,** 15, 20 and 23 to the kept
  detector's 12, where the limit was 18. The second failed too; on the first seven days
  the runs had half the kept detector's.
- **These are glint days.** The kept detector counts 84%, where days out of glint have
  96%. The third held.
- **What gain there is, is Galveston's.** At San Pedro Bay no run counts more than the
  kept detector. Off Galveston all three do on the two days of 12 June, 43, 42 and 42 and
  then 45, 45 and 46 where the kept detector counts 37 of 46 on each. On 22 June 2022 two
  of them count 34 and 32 of 50 where it counts 42.

The three runs together count 215 of 250 to the kept detector's 210, 2 points more. Under
2 points was the mark set beforehand for calling this training closed, so by a hair it
isn't; what it comes to is a gain at one of two places, in runs that differ from each
other by more than they gain. A next try would need far more windows in glint, from more
seas than the ten had.

### A usual range that doesn't turn on a few days

The rule for sun glint took four of San Pedro Bay's 15 usual days, and the limit fell from
30.3 to 21. Nothing about the sea had changed. The limit was the usual days' median plus
three times their spread, and at least 5; the spread was measured by the median distance
from the median; and of eleven whole numbers that can come out as 1 by luck.

The change, fixed for a reason before anything was reckoned, with no other rule tried: the
spread is taken as no less than the square root of the median. Ships that come
independently and stay a while give a count that spreads that much; where they come in
groups or wait for one another, more. Where the days spread more than that, nothing
changes.

The bars, set beforehand: at San Pedro Bay the limit with and without the rule for sun
glint is at most 3 apart (that one could be reckoned from figures already known, 28 and
30.3); the limit with every two of the usual days left out moves at most half as much as
it did; and every month from December 2020 to December 2021 with two counted days stays
unusual. All three held.

| San Pedro Bay | Limit as it was | Limit now |
| --- | --- | --- |
| 11 usual days, by the rule for sun glint | 21 | 28 |
| with every two of them left out | 20 to 24.9 | 26.6 to 28 |
| months unusual with some left out and not with others | 5 | none |
| 15 usual days, with the days in glint counted | 30.3 | 30.3 |
| with every two of them left out | 21 to 30.3 | 28 to 30.3 |
| months unusual with some left out and not with others | 7 | 2 |

- **The queue is as it was:** December 2020 and February, March, September, October and
  November 2021, with medians of 41 to 67.
- **Five months are no longer unusual:** November 2020 and March, April, August and
  September 2022, with 22 to 24.5. They were the five that turned on which two days were
  left out.
- **Nothing changes off Galveston or at Suez.** Their days spread more than the floor, 46
  to 89 around 58 and 22 to 51 around 26. For the long ships the limit goes from 9 to 10
  at San Pedro Bay and from 8 to 8.2 at Suez, and no month changes.

`report` now also sets the limit with every two of the usual days left out, prints how
far it moves and marks a month that is unusual with some and not with others. At the three
places no month is marked.

What this doesn't show:

- **Whether 2022 was unusual at San Pedro Bay.** The limit is the careful answer for 11
  days, not a finding that those months were usual. January and February 2022 are over it
  by 1.5 and 2, and under it with the days in glint counted.
- **That ships come independently.** The floor is the least a count can spread if they do.
  Ships that sail in groups or wait for a tide spread more, and the days' own spread has
  to show that.
- **Why two days.** Leaving two out is a choice. With more left out the limit moves more.
- **Low months.** `--low` mirrors the limit under the median. With a usual median under 9
  the floor puts it under zero, and then no month can be unusually low.

### The same anchorage by radar

At Suez Sentinel-2 counts nothing from 8 April to 31 August 2021, since all 21 searched
days are in sun glint, and of the blockage it has one day. Radar passes through cloud, and
the sun plays no part in it. `ship_counts.py radar` reads Sentinel-1 the same way: for each
day the earliest pass that shows the whole window in one image of the Planetary Computer's
terrain-corrected collection, put on the window's grid and searched by `groundtruth radar`
with the published radar detector at its own threshold. `report` counts as before: an
estimated length of 100 m and more, each ship once, fixed places left out, and the usual
range from the passes before 20 March.

The same window and year have 114 such passes, 58 at about 05:45 local time and 56 at
about 17:55, on average one every three days. All show the whole open sea, so all are
counted. 8.5 GB of images were written and deleted pass by pass. The radar detector was
made on Danish waters, and its lengths were never checked here.

Six predictions were written down before a radar image of Suez was read, with the rule
that radar is not offered as a fill for the glint months if the second fails.

| | Radar count |
| --- | --- |
| The 50 usual passes, October to 19 March | 28 to 67, median 42.5, limit 62.1 |
| 21 March | 41 |
| 24 March, evening | 75 |
| 25 and 27 March | 110, 121 |
| **2 April** | **124** |
| 5, 6 and 8 April | 81, 82, 78 |
| 14 April | 40 |
| The 41 passes of May to August | 25 to 57, median 39 |

- **The usual median is not near Sentinel-2's.** Within 30% of its 26 was predicted, so
  18 to 34: it is 42.5. This failed.
- **The blockage shows, and its highest day came later than predicted.** Both passes from
  25 to 30 March are far above the limit, as predicted. The year's highest count was to
  be one of them, and it is 2 April, four days after the ship came free. So this failed in
  its second half.
- **8 April is not under the limit.** Every pass from 8 to 30 April was to be usual again.
  The pass of 8 April counts 78; from 14 April on all are usual. This failed, as the same
  prediction did for Sentinel-2.
- **The summer is usual.** No month from May to August has a median above the limit, and
  all four lie within 30% of the usual median: 39, 38, 39.5 and 45. This held.
- **Evening passes count more than morning passes, by one ship.** Medians of 43 and 42 on
  the usual passes. This held, and says little.
- **Radar counts more than Sentinel-2 on the same days.** On 21 pairs of a radar pass
  within a day of a counted Sentinel-2 day, 29 March apart, the median difference was to
  be 6 ships or fewer. It is 15, and radar is the higher in every pair. This failed.

By the rule, then, the radar counts are not set into the gaps of the Sentinel-2 series,
and the last prediction says the same on its own: the two count at different levels. What
failed in the second is my guess of the day, not the showing. The radar series stands
beside the other with its own usual range, and read that way it has seven passes above its
limit from 24 March to 8 April where Sentinel-2 has one counted day: the queue growing
from the day after the grounding, at its longest after the ship came free, and gone by
14 April. Only one other pass of the year is above the limit, 8 January with 67, and that
is the day of Sentinel-2's own highest count outside the blockage. No pass from May to
August is.

`report` marks no month. It reads a month's median, March has seven of its ten passes
before the grounding, and April's high passes are four of ten. A queue of two weeks across
two months is seen pass by pass and not by that rule.

Why radar counts more was read after the scoring, so it is a reading and no test. On the
nine days both satellites passed, the counts rise and fall together, with a rank
correlation of 0.84. Of radar's 422 counted ships on those days, 187 have a large ship of
Sentinel-2's within 300 m, 30 a detection it estimates under 100 m, and 205 nothing. So a
longer estimate of the same ships explains little of it. One pass was read again, that of
10 October 2020, and gave the same detections as in the series: its 21 counted ships with
nothing in Sentinel-2 are all bright ship shapes of 100 m and more in the radar image. The
two passes of that day are five hours apart, and 10 of Sentinel-2's 22 ships lie where
radar had none, so ships moved in between. A guess that fits, untested: the anchorage
holds more ships at dawn and dusk than in mid-morning, when the convoy going north has
entered the canal.

What this doesn't show:

- **That the radar count is a number of ships.** No ship reports check it here, and the
  one pass looked at was looked at for false detections only, not for ships missed.
- **Which count is right where they differ.** Sentinel-2 missing ships that radar finds
  is not ruled out. No two passes are of the same hour.
- **Long ships.** Radar gives no measured shape, so there is no count of long ships.

```sh
S="uv run --group sentinel1 python scripts/ship_counts.py"
$S radar 2020-10-01 2021-09-30 --bbox 32.40 29.62 32.72 29.94 \
    --out data/sentinel1/counts/suez             # about an hour; goes on where it stopped
$S report data/sentinel1/counts/suez --usual 2020-10-01 2021-03-19 --days
```

### Radar against ship reports

At Suez nothing checks the radar count. Off Los Angeles ships report their positions, so
radar was read there: 30 passes over San Pedro Bay, six of them on days that Sentinel-2
counted too, with the day's ship reports for those six. `check` takes a radar folder now
and compares a pass with the ships on the open sea when the radar saw it. Three of the six
radar passes are five hours before Sentinel-2's, three 17 hours before.

Five predictions were written down before a pass was read.

| Day | Radar count | Ships of 100 m and more reporting at its pass | Sentinel-2 count | Reporting at its pass |
| --- | --- | --- | --- | --- |
| 26 October 2019 | 21 | 11 | 15 | 11 |
| 17 February 2021 | 71 | 49 | 61 | 49 |
| 18 April 2021 | 58 | 41 | 49 | 45 |
| 15 September 2021 | 73 | 63 | 69 | 67 |
| 14 November 2021 | 56 | 48 | 50 | 45 |
| 14 March 2022 | 32 | 24 | 22 | 25 |

- **As many ships report at both hours.** The two passes of a day were to differ by 3
  reporting ships or fewer at the median. They differ by 2. This held, and it weakens the
  guess made at Suez that the anchorage is fuller at the radar's hour: here it is not, and
  radar still counts more.
- **The radar count is not near the reporting ships.** It was to be within 25% of them on
  five of six days. It is on two, and 33 to 91% over on the others. This failed.
- **Radar counts more than Sentinel-2 here too.** The median difference was to be 5 or
  fewer. It is 7.5, and radar is the higher on all six days. This failed.
- **One in five radar detections has no reporting ship.** 85% of the counted detections
  were to lie within 200 m of a reporting ship of any length. 250 of 311 do, 80%, where
  Sentinel-2 has 255 of 266. This failed.
- **Radar finds the ships.** 85% of the reporting ships of 100 m and more were to have a
  counted detection within 200 m. 218 of 236 do, 92%, where Sentinel-2 has 229 of 242. This
  held.

So radar misses few ships and counts things that are not reporting ships. What the 61
detections without one are was read from the reports afterwards, so it is a reading. 21 of
them lie at four places that come back. Three are there on all 30 passes, and they are the
oil platforms of the Beta field. The rule for fixed places had marked none of them: a tall
structure leans toward the radar, so a pass going north puts a platform 90 to 120 m west
of where a pass going south puts it, farther than the rule's 50 m, and all passes together
show it at neither spot on 80% of them. The fourth place is there on every pass going
north and on none going south, and I can't name it. Another 26 have a reporting ship 200
to 300 m away, probably that ship. 14 have none.

**Fixed places are now looked for among the passes of one direction.** The rule follows
from how radar sees and not from a count, but it was thought of on these six days, so four
more predictions were written before it was tried. It marks three or four detections on
each of the 30 passes, as predicted. It takes nothing from a reporting ship: 218 of 236
still have a counted detection, as predicted, and all 21 detections it takes are ones
without a ship. The count was to come within 25% of the reporting ships on four days or
more and does on three. And at Suez it was to take a few from every pass. It takes none:
the 114 passes have the fixed places they had, and the surplus over Sentinel-2 stays 15.

With the rule the six radar counts are 18, 68, 55, 69, 52 and 28: 290 where 236 ships
reported, 8 to 64% more on a pass, and a median of 4.5 more than Sentinel-2. Of the 290,
232 lie on a reporting ship of 100 m and more, which are 218 ships, so 14 are a second
detection or a neighbor. 18 lie on a ship that reports a shorter length or none, and 40
on no reporting ship.

What this doesn't show:

- **Why radar counts 15 more at Suez.** The platforms were about half of radar's surplus
  over Sentinel-2 at San Pedro Bay and none of it at Suez, and at San Pedro Bay the hour
  explains nothing. Suez is [another matter](#where-radars-extra-ships-at-suez-are): a
  canal's convoys give its anchorage a daily rhythm that a port's queue doesn't have.
- **What the 40 are.** [Looked into since](#what-the-radars-own-part-is): 16 lie on a long
  ship farther than 200 m from its antenna, 7 beside a ship under way, and 17 are left.
- **Another place or season.** Six passes at one anchorage, five of them in the months of
  the queue.

The 114 radar reports of Suez and the 30 of San Pedro Bay are in the
[published dataset](https://huggingface.co/datasets/stefanlojka/groundtruth-ship-counts)
under `radar/`, the latter with their check.

```sh
$S radar 2021-04-18 2021-04-18 --bbox -118.30 33.50 -117.95 33.77 \
    --out data/sentinel1/counts/san_pedro_bay    # one call a day: days need not be in a row
$S check data/sentinel1/counts/san_pedro_bay data/ais/us/AIS_2021_04_18.zip
$S dataset data/sentinel2/counts/san_pedro_bay data/sentinel2/counts/galveston \
    data/sentinel2/counts/suez data/sentinel1/counts/suez data/sentinel1/counts/san_pedro_bay
```

### Where radar's extra ships at Suez are

What San Pedro Bay left open was looked into with what was kept, the reports of both
sensors, and no image was read. Predictions were written first here too; four of seven
held.

**Ships stay at San Pedro Bay and don't at Suez.** On the three days with the passes five
hours apart, 113 of radar's 141 counted ships at San Pedro Bay (80%) have a Sentinel-2
detection of 100 m and more within 300 m, where at least 75% were predicted. At Suez it
was 187 of 422, 44%. Far fewer of radar's ships are still in place there five hours on.

**The surplus doesn't grow with the count.** This was seen and not predicted. On the 18
Sentinel-2 days with a radar pass
within a day, radar counts 6 to 21 more, whether Sentinel-2 counts 22 or 51, and about
the same at dawn (median 14) as at dusk (18).

**It is gone in the blockage.** On 29 March 2021, when no convoy had left for six days,
Sentinel-2 counts 124. Radar has no pass that day; two days before it counts 121 and four
days after 124. Sentinel-2's count is 0.51 to 0.85 of radar's on the 18 usual pairs and
about 1.0 here, where at least 0.85 was predicted.

**The unmatched ships lie where ships wait, and on the way out.** Radar's counted ships
that Sentinel-2 has nothing near, 205 on nine days, were drawn by their positions. Half
lie in tight groups on a regular grid in the north and east of the bay, the same spots on
different days: 32 spots hold 99 of them. At dusk a string of them runs 12 km down the
middle of the bay with no matched ship on it. The matched ships lie elsewhere, mostly in
a band on the west side. A straight line was to hold 60% of the unmatched ships and holds
42 and 50%, against 7 and 18% of the matched ones: they are in groups more than on a
line.

**Sentinel-2 sees ships at those spots when they haven't left.** This was the test: on
29 March it has a detection within 300 m of 24 of the 32 spots, 75%, and on its 16 other
counted days of 3 to 22% of them, median 12%. At least 60% and under 25% were predicted.
The same spots moved 1 to 2 km in a random direction give 17%, so it is these places and
not the full bay.

The canal's convoy times fit. A circular of the canal authority of 2015 has the northbound
convoy leave Suez at 04:00 and the southbound one leave Port Said at 03:30, with 11 to 16
hours of passage (a notice of 2014 says 06:00 for the first). Radar passes at 05:44 and
about 17:50 local time and Sentinel-2 at 10:41: the northbound ships are going in at dawn,
the southbound ones are coming out at dusk, and in mid-morning neither is in the bay.

So the likely reading is the first guess after all: radar counts more at Suez because
more ships are there at its hours, in places that fill before a convoy and empty with it.
San Pedro Bay couldn't show that, having no convoys.

What this doesn't show:

- **That radar counts no more than are there.** At San Pedro Bay it counted 8 to 64% more
  than reported. Some of the 15 are the radar's own: [about 4](#what-the-radars-own-part-is),
  by the ways it overcounts there.
- **The convoys of those days.** The times are from 2014 and 2015, and the canal sets them
  daily. No ship reports and no image at the same hour check the reading.
- **Two predictions about moving ships failed.** Of the 18 reporting ships radar seemed to
  miss at San Pedro Bay, 7 were under way, where most were predicted, and 11 of the 40
  lone detections have such a ship within 1.5 km, where 15 were.

### What the radar's own part is

Two things were left: what the 40 detections with no reporting ship at San Pedro Bay are,
and how much of Suez's 15 the radar adds by itself. Both were looked into in the kept
reports again, with three predictions written first. All three held.

**A long ship reports where its antenna is.** The check takes a detection as a ship's when
it lies within 200 m of the reported position. Of the 33 lone detections that no moving
ship explains, 16 lie 205 to 265 m from a ship of 259 to 366 m that lies still, and all 16
within 25° of the line through that ship along its heading, 13 of them within 10°. By
chance 28% would; at least 15 detections and 70% were predicted. They are on the ship.
For 8 it is the ship's only detection, so the check called a found ship missed. For the
other 8 the ship has a detection already, and radar counted it twice.

| Of radar's 290 counted detections on six passes | |
|---|---|
| Within 200 m of a reporting ship | 250 |
| On a long, still ship, farther from its antenna | 16 |
| Beside a ship under way that has no other | 7 |
| Left | 17 |

So radar found 226 of the 236 reporting ships of 100 m and more, and 233 if the seven
detections beside moving ships are theirs. The 92% above understates it.

**Half of what is left is seen by Sentinel-2 too.** Ten of the 17 fall on days when
Sentinel-2 passed five hours later, and it has a detection within 300 m of five, where at
least half were predicted. Three of the 17 are one place off Long Beach on three passes.
Radar has a detection there on 9 of its 30 passes and Sentinel-2 on 45 of its 127 days:
something lies there a third of the time and doesn't report. What it is isn't known.

**Radar counts few ships twice at Suez.** Counted detections within 350 m of another, each
group less one, are 26 on the six passes at San Pedro Bay, where 10 to 30 were predicted,
and a median of 1 a pass at Suez, where 2 or fewer were.

That gives a size for the radar's own part of the 15 at Suez, by the two ways it is known
to overcount: about 1 ship counted twice, and about 3 shorter ships measured as 100 m and
more, since 7% of radar's counted ships there have a Sentinel-2 detection under 100 m and
a usual pass counts 42. The 6% left unexplained at San Pedro Bay add little to that:
[looked at](#the-17-by-eye-and-a-longer-reach-that-stays-out), 14 of the 17 are vessels.
So about 4 of the 15 are the radar's, 5 at most, and the rest is the hour.

What this doesn't show:

- **Which length is right.** The 7% takes Sentinel-2's length for the true one.
- **The check's reach.** A reach of 200 m from the antenna is short for ships of 300 m and
  more. A longer one was [tried on fresh passes](#the-17-by-eye-and-a-longer-reach-that-stays-out)
  and stays out; one that also asks for the ship's heading
  [is in `check` now](#a-reach-along-the-ships-heading).

### The 17 by eye, and a longer reach that stays out

**The 17 were looked at.** The six checked passes were read again and kept, and each of
the 17 places was cut out in both polarizations, 1.2 km across.

| What is there | Detections |
|---|---|
| A ship shape of 150 to 400 m on open water | 9 |
| The one place off Long Beach: each time an object of 100 to 130 m beside a fixed structure | 3 |
| A vessel of 120 to 150 m near the port, among small boats | 2 |
| Something between two piers in the port: a ship at a berth or the quay | 1 |
| A thin streak, 400 m long: a ship under way or an echo | 1 |
| Nothing but the crossing streaks of a very bright ship 350 m away | 1 |

So 14 of the 17 are vessels, one is false and two can't be said: of radar's 290 counted
detections, one to three lie on nothing. The kept ship reports of two hours before and
after say why some have no reporting ship. Two of the nine have a still ship reporting
250 to 290 m away that gives no length in any report: the ship itself. One has a ship of
366 m reporting from that place from nine minutes after the pass and not at it. Beside one
of the vessels near the port a vessel of 39 m reports, lying still 280 m away, as a tug
beside a barge would. Six of the nine have no report within 400 m in four hours, three of
them at the window's far edge, 24 to 30 km south. The ship reports miss ships that are
there, so "more than reported" overstates what radar adds.

**A reach by the ship's length was tried and stays out.** The rule came from geometry: a
ship reports where its antenna is, at worst at one end, and the middle of a detection on
it lies at most three quarters of its length away. So a detection would be the ship's
within 200 m or 0.75 of its length, whichever is more. It was thought of on the six
checked passes, so four predictions were written and it was tried on six of the 24 passes
never checked, picked evenly from the list before any was looked at, with the ship
reports of those days, and on the 11 counted Sentinel-2 days among its other checked
ones. What would decide was fixed beforehand: the matches it adds must lie along the
ship's heading on at least 80% of them.

| Six fresh radar passes | Reach of 200 m | Reach by length |
|---|---|---|
| Reporting ships of 100 m and more with a counted detection, of 240 | 227 (94.6%) | 232 (96.7%) |
| Counted detections with no reporting ship in reach, of 281 | 26 (9.3%) | 20 (7.1%) |

- **Radar finds the ships, held.** At least 93% were to be found with the longer reach.
- **Few detections on no ship, held.** At most 12% were predicted.
- **Sentinel-2 doesn't change, held.** 300 of 313 ships with either reach: its detection
  sits at the ship's middle.
- **Along the ship, failed.** The longer reach adds six matches. Four lie within 9° of the
  ship's heading and two lie 48° and 73° off it: 67%, and 80% was asked.

So `check` keeps its 200 m. Four of six is far above the 28% of chance, but six are few
and the rule was fixed first. A reach that also asks for the ship's heading would be
another rule with days of its own, and [got them](#a-reach-along-the-ships-heading).

On the fresh passes radar counts 281 where 240 ships reported, 17% more, 11 to 32% on a
pass, and 255 of the 281 lie on a reporting ship. On the first six it was 290 where 236
reported. With all twelve, radar finds 445 of 476 reporting ships of 100 m and more, 93%,
at the check's 200 m.

What this doesn't show:

- **Why ships that are there don't report.** Gaps in reception, lengths left out and
  vessels that carry no transponder all show here. Which is how common wasn't counted.
- **The 17 again.** One labeler looked once, at radar images alone.
- **The fresh passes' own lone detections.** The 26 there were not looked at.

### A reach along the ship's heading

The reach by length failed on two detections that lay across the ship and not along it.
The next rule asks for that. A detection farther than 200 m from a ship is the ship's too
if it lies within 0.75 of the ship's reported length and within 25° of the heading the
ship reports, or of the opposite: the ship doesn't say at which end its antenna is. A ship
that reports no heading keeps 200 m. The 25° are from the first six passes, where all 16
such detections lay within it.

Asking for the heading makes "the matches lie along the ship" true by the rule, so the
test had to be another. What can go wrong is a detection in that sector by chance: another
vessel, or an echo. Chance spreads evenly around a ship and the sector is 100 of the 360
degrees, so the detections off the heading in the same ring, times 100/260, estimate the
chance ones in it. Fixed beforehand: on twelve passes never checked, at least 8 detections
along the heading, and a chance share of at most 15% among them. The twelve are the 18
passes left with every third left out, picked before any was looked at.

| Twelve fresh radar passes | Reach of 200 m | With the reach along the ship |
|---|---|---|
| Reporting ships of 100 m and more with a counted detection, of 452 | 424 (93.8%) | 434 (96.0%) |
| Counted detections with no reporting ship in reach, of 553 | 62 (11.2%) | 42 (7.6%) |

- **Along the ship and not by chance, held.** 20 detections lie in the ring along the
  heading and one off it: a chance share of 2%. All 20 belong to still ships of 294 to
  398 m, 201 to 260 m from where the ship reports and 1 to 18° off its heading. The one
  off it belongs to a ship under way at 7.7 knots, as both did on the six passes before:
  radar shows a moving ship beside its place.
- **Radar finds the ships, held.** 96.0%, and at least 95% was predicted.
- **Few detections on no ship, held.** 7.6%, and at most 10% was predicted.
- **Ahead of the antenna, failed.** With the bridge aft, at least 70% of the 20 were
  expected ahead of the antenna. It is 9: the antenna is as often forward of what radar
  shows as aft of it, so no side can be asked for. This one decided nothing and was given
  even odds.

So the rule is in `check`, as two figures beside the 200 m ones, which stay as every
earlier check had them: `reported_counted_along` and `on_any_ship_along`. `check --kept`
adds them to passes checked before, from their kept ship reports, where the ship lengths
known now give the figures that check wrote. Two of the twelve earlier passes are left out
for that: other kept days have told more lengths since.

| Checked radar passes at San Pedro Bay | Reach of 200 m | With the reach along the ship |
|---|---|---|
| Reporting ships with a counted detection, of 861 on 22 passes | 809 (94.0%) | 828 (96.2%) |
| Counted detections on a reporting ship, of 1,035 on 22 passes | 917 (88.6%) | 953 (92.1%) |

All 24 checked passes count 1,124 where 928 ships of 100 m and more reported, 21% more and
6 to 64% on a pass, with a rank correlation of 0.94 between the two.

What this doesn't show:

- **The 25° and the 0.75.** Neither was tried at another value. The matches end at 18° and
  at 260 m, on ships up to 398 m, so nothing here lies near the far end of the reach.
- **Other places, and Sentinel-2.** One bay, where long ships lie still at anchor. The
  Sentinel-2 folders were not given the figures: its detection sits at the ship's middle.
- **Ships under way.** Their shifted detections stay unmatched.
- **One pass.** On 9 September 2021, 20 of 61 counted detections have no reporting ship in
  reach, 17 with the rule. They were not looked at.
- **Another test.** Six passes stay unread for one.

## License

The code is source-available under [MIT with a no-military condition](LICENSE): MIT's
terms, except that it may not be used for military purposes. Open source intelligence, such
as journalism, human rights research and monitoring of conflicts and military activity from
public sources, is explicitly allowed. Earlier versions, up to commit `f710b4a`, remain
under the plain MIT License.

The datasets aren't part of this repository and keep their own license:
PlanesNet and ShipsNet were assembled by Robert Hammell from Planet imagery and are
licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The images
in `docs/` come from sample scenes in those datasets and are distributed under the same
license. RarePlanes (J. Shermeyer, T. Hossler, A. Van Etten, D. Hogan, R. Lewis and
D. Kim, In-Q-Tel CosmiQ Works and AI.Reverie, June 2020) is also licensed under
CC BY-SA 4.0; credit it when sharing results or models trained on it.
[EarthView](https://registry.opendata.aws/satellogic-earthview/) images are by Satellogic,
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The plane detector
learned from RarePlanes, PlanesNet and EarthView scenes; its description file carries their
credits, and `groundtruth info` prints them.

The radar ship detector is trained on modified Copernicus Sentinel data (2026), which are
free for any lawful use, in the terrain-corrected form that Microsoft's Planetary Computer
licenses under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); on position
reports published by the Danish Maritime Authority; and on the water of the
[WorldCover](https://doi.org/10.5281/zenodo.7254221) land-cover map, also CC BY 4.0. The
Sentinel-2 ship detector is trained on Copernicus Sentinel images of the same year and the same
two other sources. The models hold none of the ships' reports or identities. Their description
files carry the credits these sources ask for, and `groundtruth info` prints them: pass them on
with the models. The Authority names no license for its ship reports; see
[DISCLAIMER.md](DISCLAIMER.md#imagery-and-data).

The no military use condition covers the code only: the datasets, the models trained on them
and the images derived from them come under the datasets' terms.

See [DISCLAIMER.md](DISCLAIMER.md) for the intended use, the limits of the models' results,
and the terms for imagery you scan.

Contributions are welcome under the [Contributor License Agreement](CLA.md); see
[CONTRIBUTING.md](CONTRIBUTING.md).
