Throughput curves from [mphot](https://github.com/ppp-one/mphot), commit `5d77712`, unchanged. Copyright Peter Pihlmann Pedersen, MIT licence (see `LICENSE-mphot.txt`).

Each file has two columns: wavelength in microns, and the fraction of light transmitted or detected.

- `filters/`: filters alone. `2mass_j.csv` is only used to convert 2MASS magnitudes.
- `systems/`: telescope and camera without the filter or atmosphere.

Other filters can be downloaded from the [SVO Filter Profile Service](http://svo2.cab.inta-csic.es/theory/fps). They are kept in the `filters` folder of `~/.fieldplacer`. If you publish results that use them, the service asks to be acknowledged.
