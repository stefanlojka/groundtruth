# Disclaimer

groundtruth is a project for research, education and open source intelligence. It finds
aircraft and ships in satellite images, and documents how well it does that. By using,
running or contributing to it, you accept the terms below.

## Civilian use, including open source intelligence

groundtruth is for civilian research, education and open source intelligence (OSINT):
independent investigation from publicly available sources, such as journalism,
fact-checking, human rights documentation, monitoring of conflicts and arms control
agreements, disaster response and academic research. Such work may observe military
aircraft, ships and installations in public imagery, and publish what it finds in the
public interest.

## No military use

groundtruth is not intended for military purposes, and the maintainer does not support or
consent to such use. For the code, this is a condition of its [license](LICENSE): the
permission to use it does not cover a military purpose. This excludes, among others:

- use by or for armed forces, defense ministries, military intelligence services or
  defense contractors in their military work;
- intelligence, surveillance, reconnaissance or battle damage assessment carried out for
  armed forces or any party to an armed conflict;
- selecting, tracking or engaging targets, or any use in weapons, weapon systems or
  military planning and operations;
- training, testing or improving models or systems for any of these purposes.

The license cannot extend this to the datasets, the models trained on them or the images
derived from them, which come under the datasets' terms (see
[Imagery and data](#imagery-and-data)); for those, it states the maintainer's wish.
Earlier versions of the code, up to commit `f710b4a`, were released under the plain MIT
License, which has no such condition.

## Lawful and responsible use

You are responsible for using groundtruth, its models and its outputs lawfully, under the
laws of every jurisdiction that applies to you, including laws on imagery of military or
other protected sites, export controls, data protection and privacy.

groundtruth is also not intended for, and the maintainer does not condone:

- surveillance of individuals, or monitoring people without a lawful basis;
- collecting, combining or publishing information that endangers people, facilities or
  vessels: in an ongoing conflict, the location or movement of forces, or of civilians,
  can put lives at risk once published;
- any activity that violates the rights or privacy of others.

Open source investigators may find the [Berkeley Protocol on Digital Open Source
Investigations](https://www.ohchr.org/en/publications/policy-and-methodological-publications/berkeley-protocol-digital-open-source)
(UN Human Rights Office and UC Berkeley Human Rights Center) a useful guide to doing this
work lawfully and ethically.

## Not for operational or safety-critical decisions

The models are experimental and make mistakes. The [README](README.md#results) gives
their measured results, and its [known limitations](README.md#known-limitations) say where
they fail. In particular:

- the tile classifiers miss many planes parked side by side and ships moored along a quay;
- the experimental plane detector finds fewer planes in PlanetScope scenes than in the
  RarePlanes scenes it was tested on;
- both report things that are not planes or ships, and their scores are a model's
  confidence, not a probability that an object is there;
- results on imagery unlike the training data (another sensor, resolution, season, region
  or processing) may be much worse than the measured ones.

A detection, or its absence, is no evidence that an aircraft or ship is or is not present.
Do not rely on groundtruth for navigation, safety, security, legal, insurance, financial
or humanitarian decisions. Check any result that matters against the imagery and
other sources.

## Imagery and data

The training datasets belong to their authors and are used under their licenses. Those of the
plane models and of the ship model for images of 3 m per pixel are all Creative Commons
Attribution-ShareAlike 4.0:

- PlanesNet and ShipsNet, assembled by Robert Hammell from Planet imagery;
- RarePlanes, by In-Q-Tel CosmiQ Works and AI.Reverie.

Images derived from them, such as those in `docs/` and the web demo's examples, are
distributed under the same license. If you share models trained on them, or results from
those models, credit the datasets; whether such a model must also be shared alike is not
settled, so read the license before you rely on either answer. See
[License](README.md#license).

The radar and Sentinel-2 ship detectors are trained on modified Copernicus Sentinel data, the
WorldCover land-cover map and ships' position reports from the Danish Maritime Authority, as
[License](README.md#license) describes. The Authority publishes the reports for free
download, but names no license for them that the maintainer could find. Its [conditions for
other data](https://web.archive.org/web/20251208140847/https://www.dma.dk/safety-at-sea/navigational-information/download-data/conditions-for-the-use-of-data),
online until at least December 2025, allowed any lawful use with credit, but didn't mention the
reports. Ask it before you rely on them for more than research. Reports name ships, and a ship can
belong to one person: combine them with other data only as data protection law allows.

You are responsible for having the right to process any imagery you scan with groundtruth,
and to share what you produce from it. Commercial imagery, including Planet, Maxar and
Airbus products, usually comes under license terms that limit how it and derived results
may be used and shared.

## Privacy

The command-line tool and the Rust library scan images on your own machine and send
nothing anywhere. The [web demo](https://huggingface.co/spaces/stefanlojka/groundtruth)
scans the images you choose in your browser: the page downloads its models, examples and
ONNX Runtime, but does not upload your images. The demo is hosted by Hugging Face and
loads ONNX Runtime from a public CDN; their own terms and privacy policies apply to those
requests.

## No warranty

groundtruth is provided "as is", without warranty of any kind, as its [license](LICENSE)
states. The authors and contributors are not liable for any claim, damage or other
liability arising from its use, including the use of its detections.

## No affiliation

groundtruth is an independent project. It is not affiliated with, endorsed by or sponsored
by Planet, Maxar, Airbus, Hugging Face, In-Q-Tel, CosmiQ Works, AI.Reverie or the authors
of the datasets it uses. Their names are used only to identify data sources and services.

## Not legal advice

This disclaimer is not legal advice. If you are unsure whether a use is lawful where you
are, ask a qualified lawyer.

## Concerns

To report misuse, a licensing problem or an error in this document, open an issue on
[GitHub](https://github.com/stefanlojka/groundtruth/issues).
