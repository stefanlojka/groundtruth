# Roadmap

What groundtruth aims to do next, in order, planned for 2027. The first phase finds ships in
free Copernicus images, with ships' own position reports as labels; the second tests and
improves the plane detector on free images of whole airports; the third brings the detectors
to where the data is and makes results easier to verify and publish. Plane detection in
PlanetScope scenes is on hold until there is imagery to train and test on.

## Phase 1: ships in Copernicus images

- **Ships in Sentinel-1 radar images.** Radar sees ships at night and through clouds, and
  Sentinel-1 data is free worldwide. Comparing detections with ships' public position
  reports (AIS) shows ships that don't report their position: a key question for research
  on illegal fishing, sanctions evasion and maritime safety. Measured on the public
  [xView3](https://iuu.xview.us/) dataset, against a classical CFAR detector as the
  baseline to beat (`scripts/xview3.py`), and compared with AIS in Danish waters
  (`scripts/sentinel1_ais.py`): on ten scenes, the baseline found 236 of 267 ships
  reporting by AIS on the open sea, correcting for the shift of moving ships along the
  satellite's track. A network trained on AIS reports alone, with no hand labels
  (`scripts/sentinel1_detector.py`), found 247 of them at about the same rate of unmatched
  detections, and on six more scenes one ship more than the baseline with a quarter fewer;
  it estimated ship lengths with a median error of about 10%, against 14 to 16% for the
  baseline. Three training runs agree closely. A look at 309 unmatched detections of an
  earlier version found 3 likely ships without AIS; most were fixed objects or second
  detections of large ships, which labels at the middle of a ship's echo have since made
  rare. Leaving out spots that were already bright on earlier days, such as buoys and
  turbines, halves the unmatched detections. On nine scenes not used before, it found more
  ships than a higher threshold with as many unmatched detections in all three training
  runs, though by a single ship in two of them. Both are in the command-line tool, as
  `groundtruth radar`. On xView3's 50 validation scenes from around the world, at the
  threshold set on Danish waters, it beat CFAR in 47 of them (F1 0.335 against 0.216), but
  not CFAR tuned on those scenes (0.418): the threshold lets through too many false
  detections there, and within 2 km of the shore it finds fewer of the labeled objects than
  CFAR. Tuned the same way, it scores 0.46 to 0.47 over three runs. Scores that adapt to
  the clutter around a detection did much better there, on sea areas left out while setting
  them (F1 0.59 to 0.61 for the best, against 0.44 to 0.46 for one fixed threshold), but
  failed a check in Danish waters: at the cutoff from xView3 the best found 4 to 8 points
  fewer of the reporting ships. So the default stays, and the README advises a fixed
  threshold of 0.55 for other seas. An adaptive one waits for a third sea to judge it by.
  Near the shore, half of xView3's labels have another within 200 m, which neither
  detector can separate, and the network scores equally bright objects lower beside land,
  probably because training leaves out the 200 m along the coast. A lower threshold there
  would reach at most a sixth of the labels. A trial that trains from 50 m off the coast
  does no harm on the Danish open sea and finds 10 to 12 of 21 reporting ships in the strip,
  against 3 to 5. On xView3 it fails the rule set beforehand: with as many detections off
  every label as the shipped runs, it reaches 32% of the 1,121 labels under 250 m from the
  shore, against 37%, and F1 falls from 0.33 to 0.28. So the shipped network stays.
- **Ships in Sentinel-2 images,** free worldwide at 10 m every few days. The same position
  reports can label them, with no hand labels, after correcting for the ships' movement
  between a report and the image. Optical images show ships only by day and through clear
  sky, and at 10 m small ships cover a few pixels, so results will be reported by ship
  length. Training and test scenes come from different days, with cloudy scenes left out.
  A first look at six windows (`scripts/sentinel2_ais.py`) shows that the reports fit the
  images to about a pixel, and that even most boats under 15 m stand out from the sea. The
  hard part is telling ships from other bright spots: brightness alone finds 83% of the
  reporting ships with 212 unmatched detections per 1,000 km². A network trained on the
  reports alone (`scripts/sentinel2_detector.py`) does: on 13 windows from seven days not used
  in training, each of three runs found 91% of 384 reporting ships with 22 to 28 unmatched
  detections per 1,000 km², where a tuned brightness baseline found 67 to 73% with as many.
  It is in the command-line tool, as `groundtruth optical`. Those windows are all in Danish
  waters. On 12 windows from US coasts, with nothing retrained, the runs found 72 to 76% of 602
  reporting ships with 54 to 58 unmatched detections per 1,000 km², and the baseline 65% with
  as many: still better, but the lead shrinks from 19 to 24 points to 7 to 10, and the
  threshold lets through twice as many. Training on US images as well didn't help by the rule
  set beforehand in a third sea, near Piraeus: with as many unmatched detections, the new
  networks found −1 to +3 points more of 282 ships than the old, and at its own threshold no
  network beat the baseline by the rule. The test is weak, as many large ships there have no
  usable reports. `reports` now checks, without a network, how many large ships in the images
  have a report: 97 to 98% in Danish waters, 90% in the US windows and 81% near Piraeus, where
  it asks for 85%. None of six more seas in a free dataset of port areas passed it; Rotterdam
  came closest, at 78% on new days. A test in a third sea waits for more complete reports.
  Five ways of adapting the threshold to each image were tried on the Danish and US windows,
  each judged on places left out while setting it, and none passed the rule set beforehand.
  Four made it stricter in images or places with much clutter: that brought the two seas
  closer together, but found fewer ships than one fixed threshold with as many unmatched
  detections. The fifth, a new score that also uses length, brightness and clutter, found more
  but drove the seas further apart, and mostly by preferring large ships, which must report.
  The number of unmatched detections differs more between days than between the two seas (14
  and 100 per 1,000 km² on two days in Chesapeake Bay), and some are plainly boats without
  AIS, so settling this takes labels that don't rest on reports alone.

Success criteria: the Sentinel-1 detector's recall and precision on xView3 published; the
Sentinel-2 detector measured the same way as the Sentinel-1 one, on days never used in
training, over several training runs, against a simple brightness baseline.

## Phase 2: planes at whole airports

The plane detector finds 95% of the planes in RarePlanes airport scenes shrunk to 3 m, all
from one satellite. Satellogic's [EarthView](https://registry.opendata.aws/satellogic-earthview/)
images are free at 1 m under CC BY 4.0, and cover at least three quarters of the 5 × 5 km
around 30 large airports. In a first look at three of them (Paris, Los Angeles and Doha),
shrunk to 3 m, the detector marked most planes; those it missed stood mainly at terminals,
in long shadows or near the edges of image tiles.

**Data.** One or two dates of each airport, all from July to December 2022, made from the
unadjusted images with one brightness scale per scene: the ready-made ones brighten each
384 m tile on its own.

- Europe: Paris Charles de Gaulle, Lisbon
- North America: Atlanta, Chicago O'Hare, Los Angeles, Dallas/Fort Worth, Denver, Phoenix,
  Houston, San Francisco, Seattle, Las Vegas, Minneapolis, San Diego, Vancouver, Mexico City
- South America: São Paulo Guarulhos, Rio de Janeiro Galeão, Brasília, Montevideo
- Africa: Johannesburg, Casablanca
- Middle East: Dubai, Doha, Jeddah
- Asia: Tokyo Haneda, Delhi, Beijing Capital
- Oceania: Sydney, Auckland

**Labels.** The detector marks the planes in the training scenes, and each scene is then
corrected by hand. Test scenes are labeled entirely by hand, so the test doesn't inherit
the detector's own mistakes. The license allows publishing the labels with the images.

**Split.** 22 airports for training and 8 for testing, on six continents and not in
RarePlanes: Denver, Vancouver, São Paulo, Johannesburg, Lisbon, Dubai, Tokyo Haneda and
Auckland. The threshold is chosen on held-back training airports, never on test airports.
Once those eight had been read for several decisions, seven more were labeled as a second
test set, for ideas that came later: Chicago Midway, Dallas Love Field, Guayaquil, Asunción,
Luanda, Kuwait and Bangkok Don Mueang.

Success criteria: recall and precision of the current detector on the 8 test airports
published first, then of one trained on the 22 others too, per airport and per plane size,
with its average precision on the RarePlanes test scenes at most 0.02 below the current
0.98. If the gain holds, the detector goes into the command-line tool and the web demo.

**First result.** On the 8 test airports the current detector finds 582 of 625 planes
(recall 0.93) with 6 other detections (precision 0.99); per airport, recall runs from 0.85
at Vancouver, under snow and long shadows, to 0.98 at Lisbon (see [eight airports in
EarthView images](../README.md#eight-airports-in-earthview-images)). It misses the largest
planes at Dubai, whose scores fall just under the threshold, and small jets parked wing to
wing at Denver: these are what the 22 training airports should teach it. The test labels,
made by eye, lacked six aircraft that turned up only when the detector marked them, so the
training scenes' labels need a close look away from the aprons too.

**Second result.** Trained on the 22 other airports too, with four of them held back to
pick the threshold, the detector finds 614 of the 625 planes at the 8 test airports (recall
0.98) with 5 other detections (precision 0.99): all of Dubai's largest planes and all but
five of Denver's (see [trained on 22 more
airports](../README.md#trained-on-22-more-airports)). Its average precision on the
RarePlanes test scenes stays at 0.98, with 24 more other detections there, and a second
seed agrees. The success criteria are met, and the detector is in the command-line tool
(`groundtruth planes`) and the web demo. The scenes and their labels are published as the
[groundtruth-airports](https://huggingface.co/datasets/stefanlojka/groundtruth-airports) dataset.

All the images are from one half-year, and they are sharper than PlanetScope's, so the
results won't show how the detector does there or in other seasons.

## Phase 3: running near the data, and verifiable results

- **Running in the Copernicus Data Space Ecosystem,** for example as an openEO process, so
  that researchers can scan an area and time range without downloading imagery.
- **Verifiable reports.** Each scan records the scene's identifier and checksum, the model
  version and its settings, and exports detections as GeoJSON, so that journalists and
  human rights investigators can check findings before they publish them. This follows the
  [Berkeley Protocol on Digital Open Source Investigations](https://www.ohchr.org/en/publications/policy-and-methodological-publications/berkeley-protocol-digital-open-source).
  In the command-line tool, `scan`, `radar` and `optical` record this provenance and
  `verify` repeats a scan or a ship search from its report; the Sentinel-1 comparison
  records the product and its checksum.

Success criteria: a working, documented openEO process or notebook, and verifiable reports
for Sentinel scans in the command-line tool.

Optional goals, as time allows, each with its own evaluation published:

- **Activity over time:** counts of planes at an airport, or ships in a port, across many
  dates, flagging unusual changes, for research on economic activity and disaster response.
  A first count is done: seven clear days at Tokyo Haneda give 104 to 124 detections on the
  ground all seven show, 0 to 4 above the planes there on the three days checked by eye (see
  [seven days at Tokyo Haneda](../README.md#seven-days-at-tokyo-haneda)). At four more test
  airports the count is within 1 of the planes at Denver and São Paulo, and 16 to 22% above
  them at Vancouver and Johannesburg, where rows of aircraft under 26 m stand; one detection
  of 381 checked is on no aircraft (see
  [four more airports](../README.md#four-more-airports-on-other-days)). Nothing is flagged
  yet: that needs more days per airport than EarthView's half-year has, a check for clouds,
  scenes taken at the same time of day, and a size for each detection, so that small
  aircraft can be left out of the count. A first size, from the detector's box and the
  plane's heading read off the scene, halves the count's distance from the planes over 14
  checked days and drops 2% of the planes, but it is good to about a tenth and one of its
  three predictions failed, so the count stays as it is (see
  [a size for each detection](../README.md#a-size-for-each-detection)). The planes Denver
  misses each have a detection of their own under the threshold: the score rises with a
  plane's size, so the smallest planes that count sit nearest it. A detector taught every
  aircraft of 15 m and more, with a second output for its size and the two scores
  multiplied, was trained and failed two of its four predictions: it halves the detections
  on smaller aircraft and doubles the planes missed, 16 to 34 over the 14 days, so the
  published detector stays (see
  [a detector taught every aircraft](../README.md#a-detector-taught-every-aircraft)). A
  size step that only removes what it is sure is small was then tried with the same two
  networks on seven fresh airports, labeled by eye before any detector ran on them. It held
  the predictions that decide: it finds 165 and 166 of the 170 planes where the published
  detector finds 165, with 45 and 43 detections on aircraft set aside against 65. On the
  same airports the two scores multiplied did better still, 31 and 35 with 164 and 167
  planes found, so the two test sets disagree about that one (see
  [seven fresh airports and a size step](../README.md#seven-fresh-airports-and-a-size-step)).
  Neither removes the aircraft too near 26 m to call, which are 24 of the 65. A third set
  was to decide which of the two takes the published detector's place, if either: five
  scenes of Omaha, Houston Hobby and Bahrain, with the rule written first. Neither passed,
  each by one plane: the first seed of both finds 100 of the 104 planes as the published
  detector does, with 19 and 15 detections on aircraft set aside against 47, and the second
  seed finds 98 where 99 were asked. So the published detector stays and the question is
  closed for these two networks (see
  [a third set](../README.md#a-third-set-and-the-published-detector-stays)).
  For ships a count over years is done, and it flags a known change: on the 79 counted
  Sentinel-2 passes over San Pedro Bay from July 2019 to December 2022, the large ships
  counted have a median of 17 a day in the first year, 51.5 from January to October 2021,
  when ships queued at anchor for Los Angeles and Long Beach, and 23 in 2022. Every month
  of the queue with two counted days is marked unusual by a rule written before any image
  was read, and none before it (see
  [ships in a bay over three and a half years](../README.md#ships-in-a-bay-over-three-and-a-half-years)).
  `scripts/ship_counts.py` reads only the window of each pass from the Planetary Computer,
  so this also scans an area and time range without keeping imagery, though not yet next to
  the data. Large ships underway are found less often than ships at anchor (15 of 22
  against 124 of 140 in the US windows), and fast boats with wakes on a rough sea are
  missed. At a second place, off Galveston, where nothing was known beforehand, the count
  first failed the check against ship reports that was fixed with it: small scattered
  clouds were counted as ships on days that passed the rule for a clear sky. A rule for
  scattered clouds followed, which counts a day only if the cloud map shows at most one
  small cloud to 10 km² of open sea, and it was checked on eight days picked anew: the rank
  correlation of count and reporting large ships is 0.87, and the count is within a quarter
  of that number on seven of the eight (see
  [a rule for scattered clouds](../README.md#a-rule-for-scattered-clouds)). The rule costs
  half the searched days off Galveston and 48 of 127 at San Pedro Bay, and a third check
  didn't show what it buys: on eight of the days it leaves out the count is within the same
  margin on seven, and the detections on no ship don't rise with the number of small clouds.
  Those days have more errors of both kinds, which cancel. No month off Galveston is
  unusual, though the container ships at anchor for Houston rose from about 5 to 28 in
  2022: tankers are most of the ships there and vary by more. The saved reports can't tell
  the kinds apart: the detector's estimated length stops rising near 190 m, so ships of
  300 m are estimated like ships of 200 m, and the container ships don't lie in a place of
  their own. A length measured from the bright shape in the image does: on eight days
  it wasn't developed on, its median error is 5%, and 34 of 38 reporting ships of 260 m
  and more measure 270 m and more, with 3 of 361 shorter ones. A day's count of such
  shapes is within 3 of the reporting long ships on seven of the eight days, though it
  orders the days less well than predicted, as the wakes of ships underway count into
  the length. The measure is in the count now, with a rule that leaves out shapes with a
  wake. Off Galveston the long ships go from a median of 2 a day to the end of 2020 to 8 to
  12 on every counted day from March to October 2022, the rise the port describes, and at
  San Pedro Bay they show the queue in every month the count of all large ships does, and
  in November 2020 too. A first check on eight cloudier days held in one of four
  predictions: only 18 of 33 reporting long ships were marked. With the cut moved from 270
  to 262 m, a second check on eight fresh days the count uses held in all four, with 33 of
  37 marked and 6 of 39 marks off a long ship. Long ships underway are left out by design,
  and some measure short. At San Pedro Bay a third check on eight days held in all four,
  with 102 of 115 reporting long ships marked and 11 of 113 marks off one. Looked at
  afterwards, the ships measuring short off Galveston are mostly reports whose name and
  size don't fit the ship in the image, and at San Pedro Bay decks that don't stand 10
  spreads over a sea with glint or waves. The measure was then mended at the seam of two
  image tiles and at the window's edge, and every day measured again: the unusual months
  stay the same. Two predictions on the sea's spread held: where it is high, long ships
  are missed (12 of 45 in the fifth of the ships with the highest, 4 of the other 184),
  and it orders the days by their misses somewhat better than the cloud map's small
  clouds do. A rule built on that, a day's long ships not counted over a spread of 36
  units, failed on six fresh days: 2 of 38 ships not marked on the rough ones against 3 of
  82 on the calm ones, where 10% and three times the share were predicted. So the tool has
  no such rule. The days with a spread over 90 units, which the check didn't reach, turned
  out to be days in sun glint, and those do miss more: see below. A third place has no ship
  reports to check it: the south end of the Suez Canal, where ships waited while the Ever
  Given blocked it in March 2021. The one counted day of the blockage has 124 large ships
  against a usual 27 and 35 long ones against 3, as predicted; the prediction that the
  count would be usual again ten days later failed, as ships were still queuing then,
  which shipping agents' figures of the time show as well. Half the searched days there
  are left out for small clouds, among them every day from May to July. On three of
  those looked at there is no cloud but sun glint, which the cloud map takes for clouds.
  With every ship of one such day labeled by eye, 14 of the 21 large ones are counted.
  That became a rule, checked at the two US places: a pass is left out of both counts if
  its glint angle, the angle between the satellite's view and the sun's mirror image on
  the sea, known from the image's metadata, is under 25°. Three predictions held on the
  days seen before, and both on seven fresh days picked by the angle alone: 13 of 41
  reporting long ships have no long shape there, and 146 of 197 large ships are counted,
  74%, where days out of glint have 96%. The rule takes every pass of May to July at all
  three places, 18, 6 and 7 of the days counted before. At San Pedro Bay it also takes
  four of the 15 days the usual range stood on. By the limit as it was, that made six
  months of 2022 unusual; the limit now has a floor, the spread of a count of ships that
  come and go independently, and moves little with any two usual days left out. On the
  glint days the detector mostly answers at the ships it misses, with a score under the
  threshold. One try at a detector trained with seas in
  glint, ten windows from the US Gulf and southeast coasts added to the Danish ones, in
  three runs: on the seven fresh days it counts 79%, 79% and 85% where the kept one
  counts 74%, with half the detections on no reporting ship and nothing lost out of
  glint. But one run misses the 5 points predicted, two find 4% to 5% fewer ships on the
  Danish validation windows, and most of the gain is one day off Galveston. So the kept
  detector and the rule stay. On eight more glint days at the two places, with nothing
  trained, the gain isn't there: the three runs count 86%, 82% and 90% where the kept
  detector counts 84%, with more detections on no reporting ship than it has, and only off
  Galveston do they count more. Still open there: many more windows in glint, from more
  seas, which need more ship reports. The limit of 25° was then checked from both sides
  on eight more days at San Pedro Bay, picked by the angle alone: just over it 54 of 58
  large ships are counted, near 32.5° 72 of 74, and just under it 49 of 57, as predicted,
  so it stays. For the days Sentinel-2 can't count, the series tool reads Sentinel-1 radar
  passes as well. Over the Suez window and year, all 114 passes are counted. They show the
  queue on seven passes from 24 March to 8 April 2021, with 124 at its longest against a
  usual 42.5, and a usual summer. But four of six predictions failed: radar counts a
  median of 15 ships more than Sentinel-2 on the same days, and the highest pass came
  four days after the ship was freed, not during the blockage. So the radar counts stand
  as a series of their own and are not set into the gaps of the Sentinel-2 one (see
  [the same anchorage by radar](../README.md#the-same-anchorage-by-radar)). Radar was
  then read at San Pedro Bay, where ships report: on six passes it finds 92% of the
  reporting ships of 100 m and more but counts 8 to 64% more than report, and as many
  ships report at its hour as at Sentinel-2's, so the hour is not the cause. About half of
  its surplus over Sentinel-2 there was three oil platforms, which the rule for fixed
  places missed because passes going north and south put a tall structure some 100 m
  apart; fixed places are now looked for by direction. At Suez that rule takes nothing.
  The 15 there are likely the hour after all: half of radar's unmatched ships lie at 32
  waiting spots and a string of them leaves the canal at dusk, the surplus is gone in the
  blockage, and Sentinel-2 has a ship at 75% of those spots on the blockage day and at 12%
  on a usual one (see
  [where radar's extra ships at Suez are](../README.md#where-radars-extra-ships-at-suez-are)). `check` and `dataset` take radar folders, and the
  reports of both places are in the dataset (see
  [radar against ship reports](../README.md#radar-against-ship-reports)). Of the 40 radar detections with no reporting ship at San Pedro Bay, 16 lie on a long
  ship farther than 200 m from its antenna and 7 beside a ship under way; 17 are left.
  The radar's own part of Suez's 15 is about 4 (see
  [what the radar's own part is](../README.md#what-the-radars-own-part-is)). The 17 were
  looked at in the radar images: 14 are vessels, one is an echo of a bright ship and two
  can't be said, so the ship reports miss ships that are there. A longer reach in `check`
  for long ships, 0.75 of the ship's length, failed on six fresh passes: two of the six
  matches it adds lie off the ship's heading (see
  [the 17 by eye](../README.md#the-17-by-eye-and-a-longer-reach-that-stays-out)). One that
  also asks for the heading held on twelve more: 20 detections along it, one off it. It is
  in `check` as figures of its own, and with it radar finds 96% of the reporting ships of
  100 m and more on 22 passes, where 200 m gives 94% (see
  [a reach along the ship's heading](../README.md#a-reach-along-the-ships-heading)).
- **Small models on low-power hardware:** speed and accuracy of the compact models, as a
  step toward running them on board satellites. A first measurement is done, on a laptop's
  cores: on one core the plane detector covers 2 km² a second and the ship detectors about
  55, and an 8-bit plane detector is a quarter the size and over three times as fast at the
  same average precision (see [on one processor core](../README.md#on-one-processor-core)).
  The Sentinel-2 ship detector computes in 8 bits too: a quarter the size, three times as
  fast on one core, with the same ships found in the validation windows and the same counts
  at San Pedro Bay within one ship a day. The radar detector in 8 bits found 3.2% fewer
  ships at one of four rates of false detections, more than the 3% allowed beforehand, and
  is not offered. A second try with twice the tiles, from other scenes, to show it its
  ranges failed the same way on the draw it was judged on, with 4.0% fewer, and passed on
  four other draws: the loss is one to three ships of 72 whatever the tiles, so it is not
  the tiles. Still open: a run on a low-power computer with its power measured; an 8-bit
  radar detector by another way, such as training it for 8 bits; and the 8-bit Sentinel-2
  detector on the test windows.

## Schedule

| Weeks | Work | Milestone |
| ----- | ---- | --------- |
| 1–6 | Sentinel-1 detector: measured on xView3, in the command-line tool | Sentinel-1 release |
| 7–18 | Sentinel-2 ship detector: scenes, labels from position reports, training, test | Sentinel-2 results |
| 19–22 | Sentinel-2 detector and verifiable reports for Sentinel scans in the command-line tool | Phase 1 release |
| 23–28 | EarthView airport scenes: even brightness, labels, hand review | Labeled airports |
| 29–34 | Plane detector tested on 8 airports, trained on 22 | Phase 2 release |
| 35–42 | openEO or Copernicus Data Space Ecosystem integration | Integration |
| 43–46 | Optional goals as time allows; final report and release | Phase 3 release |

## On hold: planes in PlanetScope scenes

The plane detector finds only 32 of the 42 planes labeled in real PlanetScope scenes, and
found 29 before it learned from EarthView airports, where the tile classifier finds 40. It
finds 95% of those in RarePlanes scenes shrunk to 3 m: PlanetScope renders planes hazier
and softer, and white planes on bright concrete are the ones it misses. No public
PlanetScope dataset labels every plane in whole airport scenes, so the detector can't learn
PlanetScope's look properly, and the test covers only two scenes from one region (see [whole
airport scenes](../README.md#whole-airport-scenes)). This work resumes if imagery becomes
available under terms that allow publishing the results.

**Data.** Two visual (RGB) orthorectified scenes, from different seasons, of each of 30 civil
airports, none in a conflict area, clipped to 5 × 5 km: about 1,500 km² in all. With less
imagery, one scene per training airport, or fewer airports.

- Europe: Frankfurt, Amsterdam Schiphol, London Heathrow, Paris Charles de Gaulle, Madrid
  Barajas, Helsinki
- North America: Atlanta, Chicago O'Hare, Los Angeles, Dallas/Fort Worth, Denver, Phoenix,
  Anchorage, Toronto Pearson, Mexico City
- South America: São Paulo Guarulhos, Bogotá, Santiago de Chile
- Africa: Johannesburg, Nairobi, Casablanca
- Middle East: Dubai, Doha
- Asia: Singapore Changi, Tokyo Haneda, Seoul Incheon, Bangkok Suvarnabhumi, Delhi
- Oceania: Sydney, Auckland

**Labels.** `scripts/planet_import.py` clips the scenes and labels the training ones with the
two models; each is then corrected by hand in `scripts/label_scenes.py`. Test scenes are
labeled entirely by hand, so the test doesn't inherit the models' own mistakes.

**Split.** 22 airports for training and 8 as test sites never seen in training: Madrid,
Helsinki, Denver, Bogotá, Nairobi, Doha, Seoul Incheon and Auckland. Epochs and the
threshold are chosen on held-back scenes of training airports, never on test airports.

**Success criteria**, measured once on the 8 test airports after the model is frozen:

- recall of at least 0.85 at a precision of at least 0.85 for planes at least 20 m long
  (now 29 of 42, a recall of 0.69);
- average precision on the RarePlanes test scenes at most 0.02 below the current 0.98;
- results per airport and per plane size published, failures included.

## Also open

- Labeled examples of ships moored along quays, to find the ships the model misses there.
  A first look at Sentinel-2 (four Danish validation windows, the open-sea filter off):
  the ship reports can label them without hand work (123 reporting ships lying still
  within 50 m of the shoreline), but the Sentinel-2 detector marks none of the 123, against
  98 of 116 on the open sea of the same windows. By eye, ships under some 50 m can't be
  told from the quay at 10 m. Training on the shore strip with those labels (208 reporting
  ships of 50 m and more in the training windows, two runs) did not work: on the validation
  windows it finds 4 and 5 of the 14 quay ships of 60 m and more, and loses 11 to 12 of the
  107 ships the detector finds on the open sea at as many detections without a ship. The
  detector stays as it is. Still open: quays in 3 m images, where smaller ships show.
