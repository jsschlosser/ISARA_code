import numpy as np
import os
from pathlib import Path
from workflow_config import load_config, remove_generated_files

def Run(config_path=None):
	"""
	Takes a set of saved retrieval dictionaries and combines them given a set of user inputs.

    :Authors: Joseph Schlosser
    :Revised: 4 Aug 2026
    :Language Revision: Python 3.12.13 (Ubuntu 26.04 LTS)    

    Requirements
    ------------ 
    * ``numpy``
    * ``os``

	"""
	config = load_config(
		config_path,
		["campaign", "resolution", "reference_platform"],
		"retrieval collation",
	) if config_path else None
	data_root = config["_data_root"] if config else Path("../ISARA_data_files")
	camp_name = config["campaign"] if config else input("Enter the campaign name in upper case (e.g., ARCSIX): ")
	camp_name_lower = camp_name.lower()
	resolution = config["resolution"] if config else input("Enter the temporal resolution of interest in seconds (e.g., 30): ")
	reference_platform = config["reference_platform"] if config else input("Enter the platform of interest (e.g., cirpas-to or MARINA-TOWER): ")
	retrieval_dir = data_root / camp_name / "Retrievals"
	collated_filename = f'{camp_name_lower}-mrg{resolution}_{reference_platform}_DataRetrievals.npy'
	IFN = sorted(
		f for f in os.listdir(retrieval_dir)
		if f.startswith(f'{camp_name_lower}-mrg{resolution}_{reference_platform}')
		and f.endswith(".npy") and f != collated_filename
	)
	if not IFN:
		raise FileNotFoundError(
			f"No retrieval files found for {camp_name_lower}-mrg{resolution}_{reference_platform} in {retrieval_dir}"
		)
	remove_generated_files(
		retrieval_dir,
		exact_names=(collated_filename,),
	)
	#IFN = [f for f in os.listdir(r'./') if (f.startswith('pacepax-mrg30_MARINA-TOWER'))&(f.endswith('.npy'))]	
	#b = range(0,40,1)#np.array([39,126,169,170,171]).astype(int)#39,126,138,169,170,171#
	#IFN2 = [IFN[i] for i in b]
	OP_Dictionary = dict()
	for input_filename in IFN:
		print(input_filename)
		output_dict = np.load(retrieval_dir / input_filename, allow_pickle=True)
		for key in output_dict.item():
			value = np.squeeze(output_dict.item().get(key)).reshape(-1,1)   
			if key in OP_Dictionary:
				OP_Dictionary[key] = np.vstack((OP_Dictionary[key], value))
			else:
				OP_Dictionary[key] = value
			
	np.save(retrieval_dir / collated_filename, OP_Dictionary)
	#np.save('pacepax-mrg30_MARINA-TOWER_DataRetrievals.npy', OP_Dictionary) 

if __name__ == "__Run__":
    Run()	