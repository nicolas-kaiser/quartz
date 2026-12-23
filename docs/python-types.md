# Type stub for the Python bindings

`crates/quartz-python/quartz.pyi` declares the types of the compiled `quartz` module. maturin
packs it into the wheel as `quartz/__init__.pyi`, together with a `py.typed` marker, so editors
and type checkers can use it. The API reference on the website reads its types from there too.

- It contains types only. Documentation text stays in the Rust doc comments, which PyO3 turns
  into docstrings.
- It is written by hand from the Rust signatures. When a binding changes, change the stub as well.
- To compare it with the compiled module:

  ```sh
  pip install mypy numpy crates/quartz-python
  echo 'quartz\.quartz' > allow.txt   # maturin's internal submodule
  python -m mypy.stubtest quartz --allowlist allow.txt
  ```

  This finds missing methods, renamed parameters and changed defaults. It cannot check that a
  type is right, because the compiled module does not expose types.
