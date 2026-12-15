:tocdepth: 1

Changelog
=========

X.Y.Z (DD-MM-YYYY)
------------------
* Add a RIME specification compiler for Stokes to correlations headers,
  ``radiomesh.rime.compile_rime``
* Accept correlations on the image side of a RIME specification: correlations
  to Stokes headers, written adjoint, and correlations to correlations headers.
  Add ``CORR_TO_STOKES_CONV`` and its adjoint, ``CORR_TO_STOKES_ADJOINT_CONV``

0.1.2 (14-07-2026)
------------------
* Add DIAG and MINVAR versions of the generated Stokes expressions (:pr:`81`)
* Extract general-purpose numba intrinsics, literals, and concurrency primitives
  into ``rarg-numba-patterns`` (:pr:`80`)
* Replace ESKernel dataclass with a StructRef ESKernel (:pr:`78`)
* Add ``w{min,max}`` and ``nw`` to WGridderParameters (:pr:`77`)
* Implement Heuristic Determination of Gridding Parameters (:pr:`75`)
* Relax literal requirements in ESKernelStructRef (:pr:`73`)
* Refactor Literal StructRef handling into base class (:pr:`66`, :pr:`67`, :pr:`68`)
* Implement a StructRef ESKernel(:pr:`64`, :pr:`69`, :pr:`70`, :pr:`71`, :pr:`72`, :pr:`76`)
* Move ``sympy`` into ``scripts`` and ``test`` dependency groups (:pr:`65`)
* Provide distinct {Boolean,Float,Integer,String}DatumLiteral types (:pr:`63`)
* Datums containing integers, booleans and strings are converted to numba {Integer,Boolean,String}Literal types (:pr:`62`)
* Create a specific FloatDatumLiteral for embedding literal floats in jitted code (:pr:`62`)
* Simplify ``DatumLiteral`` (:pr:`61`)
* Add ``is_datum_literal`` helper method (:pr:`60`)
* Expose DatumLiteral's value in jitted code (:pr:`60`)
* Add timestep, uvw_coordinate and frequency pytest fixtures (:pr:`59`)
* Move testing and dev optional dependencies into PEP 735 groups (:pr:`58`)
* Support polynomial kernels (:pr:`57`)
* Improve OS yield function calls (:pr:`56`)
* Add integer atomic locks, as well as atomic RMW (read/modify/write) operations (:pr:`55`)
* Change license to BSD3 (:pr:`52`)
* Implement atomic spin-locks (:pr:`46`)
* Ignore xarray-ms FrameConversionWarnings (:pt:`40`)
* Apply per-direction Jones terms (:pr:`39`)
* Apply the w term within the numba wgridder (:pr:`38`)
* Align the numba wgridder with the explicit gridder (:pr:`37`)
* Pre-generate expressions for converting visibilities, weights and gains to stokes parameters (:pr:`39`)
* Treat warnings as errors in py.test (:pr:`40`)
* Use ``tarfile.extractall(.., filter="data")`` (:pr:`40`)
* Ignore xarray-ms ImputedMetadataWarnings in test cases (:pr:`40`)
* Speed up DFT tests by discarding channels and imaging at a lower frequency (:pr:`38`)
* Introduce a literal WGridderParameters argumen to to the numba wgridder (:pr:`36`)
* Remove comment describing threads from a previous attempt at parallelisation of explicit_gridde (:pr:`34`)
* Add full reference gridding and wgridding implementations (:pr:`32`)
* Remove 0.5 offset from the ES kernel evaluation (:pr:`31`)
* Parametrise eval_es_kernel kernel parameter (``DatumLiteral[ESKernel]``) (:pr:`30`)
* Fix ``pol_to_stokes`` exception message (:pr:`29`)
* Datum typing updates (:pr:`28`)
* Apply ``prefer_literal=True`` to overloads and intrinsics (:pr:`27`)
* Substitute use of Literals for factory functions in numba overloads and intrinsics
  to ensure numba cache hits (:pr:`26`)
* Remove FloatLiteral type (:pr:`25`)
* Remove compound literal tests (:pr:`25`)
* Add a DatumLiteral type (:pr:`24`)
* Add an intrinsic caching test case (:pr:`22`)
* Avoid hard-coding types in the kernel positions intrinsic (:pr:`21`)
* Add a compound literal test case (:pr:`19`, :pr:`20`)
* Apply flags in gridding kernel (:pr:`18`)
* Refine FloatLiteral implementation (:pr:`17`)
* Move kernel functionality into ESKernel class (:pr:`16`)
* Move gridder argument checks into a separate function (:pr:`15`)
* Align ducc0 and numba wgridder parameters (:pr:`14`)
* Return 0 for values where the ES kernel is undefined (:pr:`13`)
* Fix construction of U from LR and RL (:pr:`12`)
* Rename KERNEL_POSITION to KERNEL_OFFSET (:pr:`11`)
* Add Github Action Issue and Pull Request templates (:pr:`10`)
* Add changelog (:pr:`10`)
* Incorporate wgridder_conventions (:pr:`9`)
* Fix zeroing es kernels outside [-1.0, 0.0] (:pr:`8`)
* Remove scipy dependency (:pr:`6`)
* Test intrinsics (:pr:`5`)

0.1.0 (04-07-2025)
------------------

* Initial release
