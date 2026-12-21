Usage
=====
Acknowledgements
----------------

ISARA is developed in collaboration with NASA Langley Research Center, Hampton University, and the University of Arizona.


Copyright
---------

.. include:: ../LICENSE


Environmental Setup
-------------------

1) Install dependencies listed in requirements.txt, including SizeDistMerge from https://github.com/bochens/SizeDistMerge.

2) Create directory for code and data files.
	.. code-block:: console

		mkdir ISARA_Repo
		cd ISARA_Repo

3) Clone ISARA.

4) Create directory for data files that includes directories for the LUT data, desired shape distributions, and each mission of interest.
	.. code-block:: console

		mkdir ISARA_data_files
		cd ISARA_data_files
		mkdir LUT_data
		mkdir ShapeDistributions
		mkdir ACTIVATE

5) Create directories for HSRL, RSP, and in situ data. Create directories for size distributiution info and retrievals 
	.. code-block:: console

		mkdir AmbientDataFiles FalconLegID HSRL InternalConsistency MatchedData Retrievals SyntheticData ExternalClosure FitSDResults InsituData RSP SDBinInfo SyntheticRetrievals

6) Place data in correct files and proceed with internal closure.


Internal Closure
----------------

Current configuration-driven execution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From the repository root, run all real retrieval and synthetic closure steps
in dependency order using the campaign-specific JSON configurations:

.. code-block:: console

   python ISARA_Workflow.py --real-retrieval ACTIVATE/configs/step_1_1_real_retrieval.json --collation ACTIVATE/configs/step_1_2_retrieval_collation.json --internal-closure ACTIVATE/configs/step_1_3_internal_closure.json --synthetic-creation ACTIVATE/configs/step_2_1_synthetic_creation.json --synthetic-retrieval ACTIVATE/configs/step_2_2_synthetic_retrieval.json --synthetic-closure ACTIVATE/configs/step_2_3_synthetic_closure.json

Replace ``ACTIVATE`` with ``PACEPAX`` to run the corresponding PACEPAX
configurations. Each stage may also be run separately by passing only its
option. Steps 1.1–1.3 create the retrieved data and fitted size distributions
required by synthetic step 2.1; steps 2.1–2.3 generate, retrieve, and analyze
the synthetic data. PACEPAX has no synthetic sample count in the historical
workflow, so its supplied synthetic configuration uses 10,000 samples.
Each step removes only its previous generated outputs before running; required
inputs, unrelated files, and subdirectories are preserved.

The prompt-based sequences below are retained as a historical reference.

The internal and synthetic closure 1-to-1 comparison plots show an
empirical 95% agreement band around the dashed 1-to-1 reference. Its constant
half-width is the 95th percentile of the absolute paired differences, rounded
up to an observed value, and it spans the observed x range. It describes the
displayed sample, not a confidence interval or guaranteed prediction interval.
The band is omitted when fewer than two finite pairs or no variation in x are
available.

1) Perform ISARA with in-situ data:
	.. code-block:: console

		cd ../ISARA_code
		python3 

	.. code-block:: python	

		import ISARA_Data_Retrieval
		ISARA_Data_Retrieval.RunISARA()
		ACTIVATE
		2
		SMPS
		100
		0
		LAS
		10000
		100
		3
		450
		470
		Blue
		550
		532
		Green
		700
		660
		Red
		1
		550
		Green
		no
		InsituData
		AerosolLUT_1000_100_0.355_650bins_2325CRI_ln2rKr_Twomey.dat
		exit()

2) Collate retrievals for internal consistency analysis:
	.. code-block:: console

		cd ../ISARA_code
		rm ../ISARA_data_diles/ACTIVATE/Retrievals/activate-mrg-activate-large-smps_hu25_DataRetrievals.npy
		python3 

	.. code-block:: python	

		import CollateDataFiles
		CollateDataFiles.Run()
		ACTIVATE
		-activate-large-smps
		hu25
		exit()

3) Perform internal consistency analysis:
	.. code-block:: console

		cd ../ISARA_code
		python3 

	.. code-block:: python
		
		import Internal_Closure_Study
		Internal_Closure_Study.Run()
		450, 550, 700
		470, 532, 660
		ACTIVATE
		-activate-large-smps
		hu25
		RHw_DLH_DISKIN_
		InletFlag_LARGE_ZIEMBA
		gpsALT_m_THORNHILL
		exit()

	.. code-block:: console	
	
		cd ../ISARA_data_files/ACTIVATE/Retrievals

Synthetic Closure
-----------------

1) Generate synthetic data:
	.. code-block:: console

		cd ../ISARA_code
		python3 

	.. code-block:: python 	

		import Synthetic_Data_Creation
		Synthetic_Data_Creation.Run()
		10000
		ACTIVATE
		3
		450
		470
		Blue
		550
		532
		Green
		700
		660
		Red
		1
		550
		Green
		-activate-large-smps
		hu25
		exit()

2) Run ISARA on synthetic data:
	.. code-block:: console

		cd ../ISARA_code
		python3 

	.. code-block:: python	

		import Synthetic_Data_Retrieval
		Synthetic_Data_Retrieval.Run()
		exit()

3) Synthetic data closure study:
	.. code-block:: console

		cd ../ISARA_code
		python3 

	.. code-block:: python
		
		import Synthetic_Data_Closure_Study
		Synthetic_Data_Closure_Study.run()
		exit()

External Closure
----------------

Current workflow (configuration-driven)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Generate ambient products and run external closure from the repository root.
The launcher prompts only for configuration-file paths when arguments are
omitted:

.. code-block:: console

   python ISARA_Workflow.py --ambient ACTIVATE/configs/ambient_combined_all_flights.json --external ACTIVATE/configs/external_closure_sphere_ss_dust_all_flights.json

This command runs only ambient-product generation and external closure; it
does not rerun retrieval, collation, or internal closure. The supplied ACTIVATE
external-closure configuration uses the archived comparison's limits of
15 km spatial separation and 6 minutes temporal separation. To rerun only
external closure using existing ambient products, pass ``--ambient`` with no
configuration files and ``--external`` with the desired configuration file.

The combined ambient JSON defines its retrieval-name prefix, three coarse-mode
assumptions, input and output subdirectories, and optional flight-date filter.
Each flight or separately recorded flight leg produces one NetCDF file. The
``coarse_assumption`` coordinate
identifies sphere, oblate 1.1 sea-salt spheroids, and inverse-top-hat dust
spheroids, respectively. Ambient mode properties have this additional
dimension; shared source measurements and size-distribution inputs are stored
once. Global and variable attributes describe the assumptions, and the global
revision history records R0--R7. The three alternatives are not composition
fractions. Legacy single-assumption configurations remain usable.
Spheroid weights are applied in the LUT directory's listing order, as in the
legacy generator; the CSV ``LUT_ID`` column is not used for matching. Each
combined file records the actual LUT order and corresponding weights in its
global attributes. Verify this order against the intended distribution when
moving or regenerating the lookup tables.

For the ``KERNEL_n22k16_181_123`` LUT, the optional
``ShapeDistributions/oblate_1_1.csv`` profile approximates an oblate
spheroid with a major-to-minor axis ratio of 1.1. Using the Dubovik
convention, it linearly interpolates in major-to-minor ratio between the
0.9129 and 0.8333 kernels, with weights 0.956136595477 and
0.043863404523, respectively. This is a weighted optical approximation, not
an exact 1.1 kernel. The profile assumes those files are entries 12 and 11,
respectively, in the LUT directory listing; check that order before use.
Select it with ``"shape_distribution_file": "oblate_1_1"`` and
``"coarse_shape_distribution": true``.

The external-closure JSON file defines the three ambient-product locations, RSP,
HSRL and periods-of-interest directories, matching tolerances and output
directory. For combined products, all three locations point to the same
directory; older separate products are also supported. Flight legs with missing
inputs are reported and skipped independently, so other matching legs on the
same date can still be compared. Set ``data_root`` to the campaign-data root; configured
subdirectories are relative to the campaign directory. The supplied all-flight
configs process every retrieval file matching the configured mission and
retrieval prefix, and every available period-of-interest date. Set
``flight_dates`` to a list of ``YYYYMMDD`` strings to limit a run; an empty list
means all available flights. Ambient outputs use the configured
``AmbientDataFiles/combined`` directory, and external-closure outputs use
``ExternalClosure/SphereFine_SS&DustCoarse`` (the same name for ACTIVATE and PACE-PAX; superseded results are kept in ``ExternalClosure/archive``). Before execution, each stage removes
previous generated external-closure files matching that stage's output patterns;
source inputs, unrelated files, and subdirectories are preserved. Combined
ambient products replace only their corresponding output files after successful
generation. For ACTIVATE R7, ambient properties and size distributions are
masked where either CDP or CAS water-equivalent volume exceeds 0.001 g/m3.
The derived ``cloud_screen_flag`` distinguishes cloud-free, cloudy, and
unknown samples. When neither measurement exceeds the threshold but either is
missing, the sample is retained as unknown. Source observations and
dry-retrieval diagnostics remain available, and external closure excludes
samples marked cloudy before collocation. Legacy ambient files without the
flag retain their previous collocation behavior.
Figures are saved
without opening plot windows by default; set ``show_figures`` to ``true`` to
display them interactively. Each matched profile also produces a top-down
longitude/latitude figure showing the mean in-situ profile location and the
HSRL-2 and RSP profile locations, with great-circle distances labeled in km.
The effective-radius profile panel labels in-situ fine and accumulation
values separately from the RSP fine-mode retrieval.
The 532-nm extinction cross-section panel compares in-situ fine and
accumulation values with RSP fine when available. ISARA cross sections are
the mode extinction coefficient divided by the corresponding mode number
concentration before altitude averaging. The exported ISARA accumulation
cross-section column likewise uses the accumulation, not fine, mode; its RSP
comparison uses the RSP fine mode.

For ACTIVATE, the production combined ambient configuration adds effective-radius
diagnostics from the existing internal-closure two-lognormal fits. To create a
separate comparison copy without repeating the optical calculations:

.. code-block:: console

   python reff_diagnostics.py --campaign-dir B:\ISARA_Repo\ISARA_data_files\ACTIVATE --input-dir B:\ISARA_Repo\ISARA_data_files\ACTIVATE\AmbientDataFiles\combined --output-dir B:\ISARA_Repo\ISARA_data_files\ACTIVATE\AmbientDataFiles\combined-reff-comparison
   python ISARA_Workflow.py --ambient --external ACTIVATE\configs\external_closure_reff_comparison.json

The output directory must not already contain the target files. Alternatively,
``ACTIVATE/configs/ambient_combined_reff_comparison.json`` enables the same
diagnostics during a full ambient generation. The comparison paths preserve the
production R7 products and closure plots. The fit archive must match the collated
retrievals and the corresponding flight data; mismatches stop processing.

The fits are to the dry SMPS+LAS number distribution over its available size
range, not a new fit to ambient data. Each fitted distribution is shifted by
the ISARA growth factor, then integrated over 0.001--1 um and 0.1--1 um
diameter for fine and accumulation reff, respectively, using exact truncated
lognormal moments. The curve is
extrapolated where these ranges extend beyond the measurements. Correlation is
calculated for the original dry fit, not for the extrapolation. Fitted radii
are retained only for correlation strictly greater than 0.9, before altitude
averaging; invalid fits are omitted. Correlation and the base-10 logarithm of
its p-value are retained as dry-fit diagnostics, including for cloudy or
low-correlation samples. The status identifies rejected and cloudy samples.
The correlation threshold does not validate the extrapolated radius.
Coarse reff remains the unfitted ambient distribution value.
The source LAS (diameter below 1 um) and SMPS reff values are native dry
measurements, not ambient-adjusted. They integrate the available instrument
bins, assuming constant dN/dlog10(D) within each bin; coverage fractions are
saved in the products. Missing or negative bins are excluded, so incomplete
coverage can bias these values. Cloudy samples are removed. Profile error
bars represent altitude-bin variability, not uncertainty in the fit or
extrapolation. A separate larger reff comparison profile accompanies each
eligible multi-panel profile.

The effective-variance panel shows the in-situ accumulation mode alongside
the RSP fine-mode reference. The LDR panel identifies the instrument and
wavelength of each series; HSRL uses diamonds and ISARA uses circles.
Individual profile figures are saved only when at least four altitude bins
contain finite paired in-situ and HSRL 532-nm extinction values. This
figure-only threshold does not exclude profiles from the combined all-flight
1-to-1 figure. Every panel of that figure includes only altitude bins with
finite paired in-situ and HSRL 532-nm extinction values, as well as a finite
pair for that panel's quantity. Profiles with one or two qualifying pairs are
gray and profiles with more than two are blue; counts are specific to that
panel's quantity and wavelength. The dashed line is the 1-to-1 reference.
Panels with extreme outliers use a symmetric logarithmic axis, indicated on the
panel, to include those points without compressing the central data range.
In-situ and HSRL profiles use the same 150 m altitude intervals, labeled by
their lower edge. The HSRL-derived particle-shape classification uses those
same intervals.
HSRL LDR profiles use same-wavelength extinction-weighted means within each
altitude bin; the error bars show the weighted sample spread, not measurement
uncertainty. Only paired finite LDR and positive finite extinction values
are used. The reported column mean uses the same weights across all bins.
Extinction-weighted LDR is a diagnostic average, not necessarily the
depolarization ratio of a combined backscatter signal. HSRL 1064-nm extinction
is derived using an assumed lidar ratio.
Negative HSRL lidar-ratio samples are excluded before altitude averaging.

Package combined ACTIVATE ambient files by deployment with:

.. code-block:: console

   python package_ambient_deployments.py ACTIVATE\configs\ambient_deployment_archives.json

The configuration selects files by a filename regular expression containing a
named ``date`` group in YYYYMMDD format, and specifies inclusive deployment
start and end dates. The archive template accepts ``{name}`` and ``{year}``,
where the year is taken from the deployment end date. Archives are written to
``AmbientDataFiles\deployments``. Existing archives are never overwritten, and
missing deployments or invalid matched dates stop the operation.

The coarse-inclusive number, surface-area, and volume size-distribution
profiles use discrete color bins with finer bounds at coarse-mode
concentrations. Each quantity uses the same scale for its fine and coarse
diameters; these bounds differ from the fine-only profiles. Coarse
distributions are interpolated separately for each sample onto the plotted
diameter grid before altitude binning. Panel (a) shows only the stored dry
fine-mode distribution. Panel (b) uses stored ambient fine-mode diameters,
including diameters above 1 micrometre, and the ambient CAS distribution.
For each sample, the fine distribution takes priority over CAS within its
valid interpolation range (between the first and last positive fine-bin
centres); above 1 micrometre CAS is used elsewhere. The overlapping
measurements are not added. Number concentrations in both panels are at
ambient temperature and pressure.
Fine-only figures are saved when no coarse distribution is available; otherwise
the coarse-inclusive figures replace them.

The component profile shows fine- and accumulation-mode extinction and
backscatter, and selected total extinction and backscatter
at 355, 532, and 1064 nm. Coarse-mode extinction and backscatter are
shown separately for altitude bins selected as sea-salt spheroids, dust
spheroids, or spheres. The dust and sea-salt curves are alternative
coarse-mode assumptions selected using HSRL LDR and lidar ratio; they are not
independently measured composition fractions. Spherical bins include fallbacks
where classification inputs are missing. Accumulation is 0.1--1 micrometre
diameter and is part of the fine mode, not an additional contribution to it.
Horizontal bars show the sample standard deviation within each altitude bin,
not propagated retrieval uncertainty. The binning convention records zero
spread when a bin has fewer than two valid samples.

The 532-nm coarse-to-total extinction profile and its column summary use
binned coarse and total extinction at the same wavelength. The plotted spread
uses the existing independent-error propagation of the two within-bin sample
spreads; it does not account for their covariance.

PACEPAX all-flight configurations are stored in ``PACEPAX/configs``. Generate
the four ambient products and run the sea-salt/dust external-closure study with:

.. code-block:: console

   python ISARA_Workflow.py --ambient PACEPAX/configs/ambient_sphere_all_flights.json PACEPAX/configs/ambient_inverse_tophat_seasalt_all_flights.json PACEPAX/configs/ambient_equiprobable_seasalt_all_flights.json PACEPAX/configs/ambient_equiprobable_dust_all_flights.json --external PACEPAX/configs/external_closure_sphere_ss_dust_all_flights.json

After ambient products are generated, the sphere-only external closure can be
run separately:

.. code-block:: console

   python ISARA_Workflow.py --external PACEPAX/configs/external_closure_sphere_only_all_flights.json

The prompt-based command sequence below is retained for historical reference.

1) Generate ambient data files assuming coarse mode is spherical sea salt:
	.. code-block:: console

		cd ../ISARA_code
		mkdir ../ISARA_data_files/ACTIVATE/AmbientDataFiles/
		mkdir ../ISARA_data_files/ACTIVATE/AmbientDataFiles/Sphere_kappa0-cri1-33
		python3 

	.. code-block:: python
		
		import Gen_Amb_Data_Files
		Gen_Amb_Data_Files.Run()
		ACTIVATE
		10.5067/ASDC/SUBORBITAL/ACTIVATE/Analysis/ISARA_1
		-activate-large-smps
		SMPS
		AmbientDataFiles/Sphere_kappa0-cri1-33
		hu25
		6
		Added 'coarse_dndlogdp' and associated dimensions and lower/upper cutoff diameters to the 'derived' group; Added veff variable for all modes to 'derived' group; Corrected units of reff to be um. Extended SD truncation to 2 um for the retrieval step; Extended dry RRI search range to 1.51--1.55 from 1.52--1.54; Set coarse-mode non-absorbing portion to 0. Corrected calculation of f(RH) from ISARA measurements. Lowered gamma adjustment RH to 0 from 40. Spheres assumed for coarse-mode; Data produced with SIR SCA instead of MOPSMAP; Fixed long names of source variables to include id.
		no
		AerosolLUT_1000_100_0.355_650bins_2325CRI_ln2rKr_Twomey.dat
		0
		no
		1.33
		0
		180
		RHw_DLH_DISKIN_
		yes
		CAS,CDP,FCDP
		20
		1
		no
		exit()

2) Perform external consistency analysis assuming all particles are spheres
	.. code-block:: console

		cd ../ISARA_code
		mkdir ../ISARA_data_files/ACTIVATE/ExternalClosure/
		mkdir ../ISARA_data_files/ACTIVATE/ExternalClosure/SphereFine_SS&DustCoarse
		python3 

	.. code-block:: python
		
		import Collocate_and_Plot_Amb_Data
		Collocate_and_Plot_Amb_Data.Run()
		ACTIVATE
		Sphere_kappa0-cri1-33
		Sphere_kappa0-cri1-33
		ExternalClosure/SphereFine_SS&DustCoarse
		KingAir
		Falcon
		FalconLegID
		exit()

When both RSP and HSRL observations are available within the configured
space-time search radius, collocation selects the nearest pair whose total AOD
agrees within an absolute tolerance of 0.04 at each shared finite wavelength
(355 and/or 532 nm). RSP total AOD is the sum of its fine, sea-salt/coarse, and
dust mode AODs; a wavelength with a missing component is not used for matching.
RSP candidates must also pass the existing normalized-cost filter. If no pair
meets the AOD criterion for an in-situ sample, the original space-time matches
are retained as a fallback. Vertical-profile figures show RSP fine,
sea-salt/coarse, and dust effective-radius and effective-variance references;
sea-salt/coarse and dust share the coarse-mode subplots.
