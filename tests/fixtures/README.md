# Verification fixtures

`sface-identity-negative.png` is the Eileen Collins image in scikit-image v0.25.2. Scikit-image documents the original NASA photograph as public domain. ChronoMorph uses it only as the distinct-identity negative in the offline engineering test. [Source data and attribution](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)

The positive cases use the repository's synthetic illustrations and a deterministic local lip deformation. These fixtures exercise the pinned implementation on known inputs. Population calibration requires independently labeled age, expression, identity, and capture variation.
