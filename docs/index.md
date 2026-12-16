---
myst:
  html_meta:
    description: Find the best place on your detector for a target and its comparison stars, for precise differential photometry with any imaging instrument.
---

# fieldplacer

**The best place on your detector for a target and its comparison stars.**

Differential photometry is only as good as the comparison stars that fit on the detector
beside the target. fieldplacer tests positions across the detector, avoids bad pixels, and
predicts the precision you would get at each. It then tells you where to point.

![A sky survey image of the field, with the target, its comparison stars and the best position of the detector drawn on it](images/example.jpg)

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Try it
:link: quick_start
:link-type: doc

Install it, and find the best position for a target.
:::

:::{grid-item-card} Use your own instrument
:link: instruments
:link-type: doc

Describe any telescope and camera once, from one of its images or by hand.
:::

:::{grid-item-card} Trust the numbers
:link: precision
:link-type: doc

What the predicted precision includes, and which comparisons are reliable.
:::

:::{grid-item-card} How it works
:link: how_it_works
:link-type: doc

How positions are tested, and how to point so that the target lands on the right pixel.
:::
::::

It is free to use and adapt under the
[BSD 3-clause licence](https://github.com/mhooton/fieldplacer/blob/main/LICENSE).
[Tell us](https://github.com/mhooton/fieldplacer/issues) if something is wrong or unclear.

Until December 2026 it was called goibniu. If you used it then, see
[what has changed](changelog.md).

```{toctree}
:hidden:
:caption: Start here

quick_start
instruments
precision
```

```{toctree}
:hidden:
:caption: Reference

running
resuming
settings
star_catalogue
outputs
how_it_works
```

```{toctree}
:hidden:
:caption: Help

troubleshooting
changelog
```
