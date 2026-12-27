# Errors

Every error that HMLC raises on purpose is an `HMLCError`. Each subclass also derives from the
built-in error that fits it, so `except ValueError` keeps working. A message names the
document, file, line or node concerned and ends with what to do.

```python
import hmlc

try:
    hmlc.load_model("hydar", hmlc.load_example().taxonomy)
except hmlc.HMLCError as error:
    print(type(error).__name__, isinstance(error, LookupError))
    print(error)
```

```text
MethodNotAvailableError True
unknown method 'hydar'. Did you mean 'hydra' or 'radar'? `hmlc methods` lists them all.
```

::: hmlc.errors
    options:
      heading_level: 2
      show_root_heading: false
      show_root_toc_entry: false
