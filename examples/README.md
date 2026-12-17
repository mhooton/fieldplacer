Results for the supplied SPIRIT instrument:

```bash
fieldplacer --target 2635476908753563008 --optimize --save --viz --map
fieldplacer --batch targets.txt --optimize
fieldplacer --group m67.txt --absolute --exposure most --snr 400 --save --viz
fieldplacer --group m67.txt --absolute --dither 5 --save --viz
```

The target of the first is TRAPPIST-1. The last two are ten stars in the open cluster M67, observed together at one pointing, then at five. They need fieldplacer 0.2.0.
