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

1) Install dependencies listed in requirements.txt. SizeDistMerge is maintained separately at https://github.com/bochens/SizeDistMerge; install it from its repository following that project's instructions.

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

The internal, synthetic and external closure 1-to-1 comparison plots show a
fitted linear relationship with a shaded pointwise 95% confidence interval
for the fitted mean. The dashed diagonal remains the exact 1-to-1 reference;
the confidence band is omitted when fewer than three finite pairs or no
variation in the x values are available.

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

   python ISARA_Workflow.py --ambient ACTIVATE/configs/ambient_sphere_all_flights.json ACTIVATE/configs/ambient_inverse_tophat_seasalt_all_flights.json ACTIVATE/configs/ambient_inverse_tophat_dust_all_flights.json --external ACTIVATE/configs/external_closure_all_flights.json

Each ambient JSON file defines its retrieval-name prefix, coarse-mode model,
input and output subdirectories, and optional flight-date filter. The
external-closure JSON file defines the three ambient-product locations, RSP,
HSRL and periods-of-interest directories, matching tolerances and output
directory. Set ``data_root`` to the campaign-data root; configured
subdirectories are relative to the campaign directory. The supplied all-flight
configs process every retrieval file matching the configured mission and
retrieval prefix, and every available period-of-interest date. Set
``flight_dates`` to a list of ``YYYYMMDD`` strings to limit a run; an empty list
means all available flights. Ambient outputs use the configured
``AmbientDataFiles/<product>`` directories, and external-closure outputs use
``ExternalClosure/Sphere_kappa0-cri1-33``. Before execution, each stage removes
previous generated files matching that stage's output patterns; source inputs,
unrelated files, and subdirectories are preserved. For a date-filtered ambient
run, cleanup is limited to output files for those dates. Figures are saved
without opening plot windows by default; set ``show_figures`` to ``true`` to
display them interactively. Each matched profile also produces a top-down
longitude/latitude figure showing the mean in-situ profile location and the
HSRL-2 and RSP profile locations, with great-circle distances labeled in km.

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
		mkdir ../ISARA_data_files/ACTIVATE/ExternalClosure/Sphere_kappa0-cri1-33
		python3 

	.. code-block:: python
		
		import Collocate_and_Plot_Amb_Data
		Collocate_and_Plot_Amb_Data.Run()
		ACTIVATE
		Sphere_kappa0-cri1-33
		Sphere_kappa0-cri1-33
		ExternalClosure/Sphere_kappa0-cri1-33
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
