import Load_Size_Dists
import Stats_Code
import csv
import numpy as np
import datetime
import itertools
import matplotlib as mpl
import matplotlib.pyplot as plt 
from matplotlib.ticker import MaxNLocator
from matplotlib.dates import DayLocator, HourLocator, DateFormatter
from matplotlib.colors import LogNorm
from matplotlib import cm
from matplotlib import rc
from matplotlib.collections import PolyCollection
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.offsetbox import AnchoredText#
from mpl_toolkits.basemap import Basemap
from mpl_toolkits import mplot3d
from mpl_toolkits.mplot3d import Axes3D
from pylab import rcParams#   
from pathlib import Path
from workflow_config import load_config, remove_generated_files


def run(config_path=None):
  """
  Performs consistency analyses on a configured campaign's synthetic dataset.
  
  :Authors: Joseph Schlosser
  :Revised: 4 Aug 2026
  :Language Revision: Python 3.12.13 (Ubuntu 26.04 LTS)    
  
  Requirements
  ------------ 
  * ``numpy``
  * ``datetime``
  * ``itertools``
  * ``matplotlib``
  * ``mpl_toolkits``
  * ``pylab``
  """ 

  def grabvalues(
      dictionaryname,
      startofkeyname
    ):
      OP = dict()
      io = 0
      for key in dictionaryname.item():
        if key.startswith(startofkeyname):
          #print(key,io)
          value = dictionaryname.item().get(key)
          OP[io] = value.T
          io += 1
      return OP  
  def flatten(l):
      return [item for sublist in l for item in sublist]#
  def Line(m,x,b):
      y = m*x + b
      return y#
  def getPercentileList(
      prctile,
      suffix
    ):
      prctile_lst = np.array([f"{x}_percentile_{suffix}" for x in prctile])
      return prctile_lst  

      
  bds1 = np.vstack((np.hstack((0,1,2,range(5,60,5))),np.hstack((0,1,2,range(5,60,5)))))
  bds2 = np.vstack((np.hstack((0,1,2,range(5,60,5))),np.hstack((0,1,2,range(5,60,5)))))
  bds3 = np.vstack((np.hstack((0,1,2,range(5,60,5))),np.hstack((0,1,2,range(5,60,5)))))
  bds4 = np.hstack((0,1,2,range(400,4800,400)))#np.vstack((np.hstack((0,1,2,range(50,600,50))),np.hstack((0,1,2,range(50,600,50)))))  

  fs = 14
  lw = 1.5

  Bin = dict()
  Lst = ["RRI","IRI","Kappa","fRH"]
  Bin["IRI"] = np.arange(0.0, 0.08, 0.002).reshape(-1) 
  Bin["RRI"] = np.arange(1.52, 1.54, 0.001).reshape(-1) 
  Bin["Kappa"] = np.arange(0.0, 1.40, 0.1).reshape(-1) 
  Bin["fRH"] = np.arange(1, 3, 0.5).reshape(-1) 
  N = len(bds1[0,:])-1
  Jet = plt.get_cmap('jet', N)
  newcolors = Jet(np.linspace(0, 1, N))
  wht = np.array([1, 1, 1, 1])
  gry = np.array([0.75, 0.75, 0.75, 1])
  blk = np.array([0, 0, 0, 1])
  newcolors[0, :] = wht
  newcolors[-1, :] = blk
  newcolors = np.vstack((gry,newcolors))
  cmap = ListedColormap(newcolors)
  resolution = np.array([60]) #
  prctile = [0,10,50,68,90,95,100]
  prctile_lst_b = getPercentileList(prctile,"B")
  prctile_lst_ab = getPercentileList(prctile,"AB")
  prctile_lst_rb = getPercentileList(prctile,"RB")
  prctile_lst_arb = getPercentileList(prctile,"ARB")
  prctile_lst_x = getPercentileList(prctile,"x")
  prctile_lst_y = getPercentileList(prctile,"y")
  #cmap = 'jet'
  #print(cmap[0])#  

  rcParams['font.size'] = fs
  #rcParams['axes.formatter.useoffset'] = False    
  plt.rcParams.update({'font.size': fs})
  plt.rcParams['font.family'] = 'serif'
  plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']   #
  plt.rcParams.update({'mathtext.fontset': 'stix',
   'mathtext.rm': 'Times New Roman',
   'mathtext.it': 'Times New Roman:italic',
   'mathtext.bf': 'Times New Roman:bold'})  

  config = load_config(
      config_path,
      [
          "campaign",
          "synthetic_retrieval_filename",
          "synthetic_retrieval_subdirectory",
          "internal_stats_filename",
      ],
      "synthetic-closure study",
  ) if config_path else None
  data_root = config["_data_root"] if config else Path("../ISARA_data_files")
  campaign = config["campaign"] if config else "ACTIVATE"
  instrument_label = {
      "ACTIVATE": "FIMS&LAS",
      "PACEPAX": "UHSAS&APS",
  }.get(campaign.upper(), "size_distribution")
  synthetic_retrieval_dir = data_root / campaign / (
      config["synthetic_retrieval_subdirectory"] if config else "SyntheticRetrievals"
  )
  synthetic_retrieval_dir.mkdir(parents=True, exist_ok=True)
  retrieval_filename = (
      config["synthetic_retrieval_filename"]
      if config
      else "activate_Synthetic_retrievals.npy"
  )
  output_filename = synthetic_retrieval_dir / retrieval_filename
  print(output_filename)
  OP_Dictionary = np.load(output_filename, allow_pickle=True)
  internal_stats_path = (
      data_root / campaign / config["internal_stats_filename"]
      if config
      else data_root / campaign / "InternalConsistency" / "activate-mrg-activate-large-smps_hu25_DataRetrievals_SD_stats.csv"
  )
  if not internal_stats_path.is_file():
      raise FileNotFoundError(
          f"Internal size-distribution statistics file does not exist: {internal_stats_path}"
      )
  remove_generated_files(
      synthetic_retrieval_dir,
      prefixes=("Synthetic_DataRetrievals_", f"Synthetic_{instrument_label}_dry"),
      exclude_names=(retrieval_filename,),
  )
  CRI_flag = grabvalues(OP_Dictionary,'attempt_flag_CRI')[0]
  Npt00 = np.nansum(CRI_flag == 0)
  print(f'Number of points without enough data: {Npt00}')
  Npt01 = np.nansum(CRI_flag == 1)
  Npt02 = np.nansum(CRI_flag == 2)
  print(f'Attempts made: {Npt01+Npt02}')
  print(f'Number of successful CRI retrievals: {Npt02}')    
  print('(Successes)/(Attempts)x100: %i'%((Npt02/(Npt01+Npt02))*100),'%')
  k_flag = grabvalues(OP_Dictionary,'attempt_flag_kappa')[0]
  Npt10 = np.nansum(k_flag == 0)
  print(f'Number of points without enough data: {Npt10}')
  Npt11 = np.nansum(k_flag == 1)
  Npt12 = np.nansum(k_flag == 2)
  print(f'Attempts made: {Npt11+Npt12}')
  print(f'Number of successful kappa retrievals: {Npt12}')    
  print('(Successes)/(Attempts)x100: %i'%((Npt12/(Npt11+Npt12))*100),'%') 

  dry_wvl = OP_Dictionary.item().get('dry_wavelengths')  
  wet_wvl = OP_Dictionary.item().get('wet_wavelengths') 
  scattering_wavelengths = [int(value) for value in dry_wvl["sca"]]
  absorption_wavelengths = [int(value) for value in dry_wvl["abs"]]
  if len(scattering_wavelengths) != 3 or len(absorption_wavelengths) != 3:
      raise ValueError("Synthetic closure currently requires three dry scattering and absorption channels.")
  wet_wavelengths = [int(value) for value in wet_wvl["sca"]]
  if len(wet_wavelengths) != 1:
      raise ValueError("Synthetic closure currently requires one humidified scattering channel.")
  wet_wavelength = wet_wavelengths[0]
  primary_sca_wavelength = scattering_wavelengths[1]
  primary_abs_wavelength = absorption_wavelengths[1]
  wvl = [value / 1000 for value in scattering_wavelengths + absorption_wavelengths]
  IRI = grabvalues(OP_Dictionary,'dry_IRI')[0]
  RRI = grabvalues(OP_Dictionary,'dry_RRI')[0]
  kappa = grabvalues(OP_Dictionary,'kappa')[0]  
  Sc = dict()
  Abs = dict()
  SSA = dict()
  Cal_Sc = dict()
  Cal_Abs = dict()
  Cal_SSA = dict()
  Lwvl = len(dry_wvl["sca"])
  for iwvl in range(Lwvl):
      Sc[f'{dry_wvl["sca"][iwvl]}'] = grabvalues(OP_Dictionary,f'dry_meas_sca_coef_{dry_wvl["sca"][iwvl]}')[0]
      Abs[f'{dry_wvl["abs"][iwvl]}'] = grabvalues(OP_Dictionary,f'dry_meas_abs_coef_{dry_wvl["abs"][iwvl]}')[0]
      SSA[f'{dry_wvl["sca"][iwvl]}'] = Sc[f'{dry_wvl["sca"][iwvl]}']/(Sc[f'{dry_wvl["sca"][iwvl]}']+Abs[f'{dry_wvl["abs"][iwvl]}'])
      Cal_Sc[f'{dry_wvl["sca"][iwvl]}'] = grabvalues(OP_Dictionary,f'dry_cal_sca_coef_{dry_wvl["sca"][iwvl]}')[0]
      Cal_Abs[f'{dry_wvl["abs"][iwvl]}'] = grabvalues(OP_Dictionary,f'dry_cal_abs_coef_{dry_wvl["abs"][iwvl]}')[0]
      Cal_SSA[f'{dry_wvl["sca"][iwvl]}'] = grabvalues(OP_Dictionary,f'dry_cal_SSA_{dry_wvl["sca"][iwvl]}')[0] 
  x0 = dict()
  x0[0] = Sc
  x0[1] = Abs   
  Sc_wet = grabvalues(OP_Dictionary,f"wet_meas_sca_coef_{wet_wavelength}")[0]
  SSA_wet = Sc_wet/grabvalues(OP_Dictionary,f"wet_meas_ext_coef_{wet_wavelength}")[0]
  fRH = grabvalues(OP_Dictionary,'meas_fRH')[0]
  Cal_Sc_wet = grabvalues(OP_Dictionary,f"wet_cal_sca_coef_{wet_wavelength}")[0]
  Cal_SSA_wet = grabvalues(OP_Dictionary,f"wet_cal_ext_coef_{wet_wavelength}")[0]
  Cal_fRH = grabvalues(OP_Dictionary,'cal_fRH')[0]  
  x1 = dict()
  x1[0] = Sc_wet
  #y1[1] = SSA_wet[0]
  x1[1] = fRH 
  y0 = dict()
  y0[0] = Cal_Sc
  y0[1] = Cal_Abs   
  y1 = dict()
  y1[0] = Cal_Sc_wet
  y1[1] = Cal_fRH 
  fit_params_mode0 = np.squeeze(grabvalues(OP_Dictionary,'SD_fit_params_mode0')[0])
  fit_params_mode1 = np.squeeze(grabvalues(OP_Dictionary,'SD_fit_params_mode1')[0]) 

  fitparams = np.column_stack((fit_params_mode0,fit_params_mode1))
  stats_fitparams = Stats_Code.Survey(fitparams.T,prctile) 

  cols = ["param","0","50","68","95","100","mn","xstdev","confint-","confint+","npt"]
  colnames = ','.join(e for e in cols)  
  rows = ["mode0_N","mode0_GM","mode0_GSD","mode1_N","mode1_GM","mode1_GSD"]
  str_data = np.char.mod("%10.6f", stats_fitparams)
  str_data= np.column_stack((rows,str_data.T))
  output_filename = synthetic_retrieval_dir / "Synthetic_DataRetrievals_SD_Fit_stats.csv"
  with open(output_filename, 'w') as f:
       np.savetxt(f, str_data, delimiter=', ', fmt='%s', header=colnames)   

  # Paired retrieval outputs are generated by Synthetic_Data_Retrieval.Run().
  data = OP_Dictionary.item()
  required_clean_keys = (
      'clean_dry_IRI_unitless',
      f'clean_kappa-{wet_wavelength}_unitless',
      f'wet_uncert_kappa_{wet_wavelength}_unitless',
      f'wet_fit_accepted_candidate_count_{wet_wavelength}_unitless',
      'clean_dry_fit_ssa_agreement_tolerance_unitless',
      'clean_dry_fit_ssa_agreement_max_abs_residual_unitless',
      'clean_dry_fit_ssa_agreement_passed_unitless',
      'clean_dry_fit_ssa_agreement_candidate_count_unitless',
      'clean_dry_fit_ssa_valid_channel_count_unitless',
      'clean_dry_fit_ssa_fallback_used_unitless',
  )
  missing_clean_keys = [key for key in required_clean_keys if key not in data]
  if missing_clean_keys:
      raise ValueError(
          "Paired clean-optical retrieval diagnostics are missing. "
          "Rerun Synthetic_Data_Retrieval.Run() before the closure study; "
          f"missing keys: {', '.join(missing_clean_keys)}"
      )

  def diagnostic_array(key):
      return np.asarray(data[key], dtype=float).reshape(-1)

  truth = {
      'RRI': diagnostic_array('synthetic_RRI'),
      'IRI': diagnostic_array('synthetic_IRI'),
      'Kappa': diagnostic_array('synthetic_kappa'),
  }
  noisy_estimate = {
      'RRI': diagnostic_array('dry_RRI_unitless'),
      'IRI': diagnostic_array('dry_IRI_unitless'),
      'Kappa': diagnostic_array(f'kappa-{wet_wavelength}_unitless'),
  }
  clean_estimate = {
      'RRI': diagnostic_array('clean_dry_RRI_unitless'),
      'IRI': diagnostic_array('clean_dry_IRI_unitless'),
      'Kappa': diagnostic_array(f'clean_kappa-{wet_wavelength}_unitless'),
  }
  uncertainty = {
      'RRI': diagnostic_array('dry_uncert_RRI_unitless'),
      'IRI': diagnostic_array('dry_uncert_IRI_unitless'),
      'Kappa': diagnostic_array(f'wet_uncert_kappa_{wet_wavelength}_unitless'),
  }
  clean_uncertainty = {
      'RRI': diagnostic_array('clean_dry_uncert_RRI_unitless'),
      'IRI': diagnostic_array('clean_dry_uncert_IRI_unitless'),
      'Kappa': diagnostic_array(f'clean_wet_uncert_kappa_{wet_wavelength}_unitless'),
  }
  score = {
      'RRI': diagnostic_array('dry_fit_score_unitless'),
      'IRI': diagnostic_array('dry_fit_score_unitless'),
      'Kappa': diagnostic_array(f'wet_fit_score_{wet_wavelength}_unitless'),
  }
  accepted_count = {
      'RRI': diagnostic_array('dry_fit_accepted_candidate_count_unitless'),
      'IRI': diagnostic_array('dry_fit_accepted_candidate_count_unitless'),
      'Kappa': diagnostic_array(
          f'wet_fit_accepted_candidate_count_{wet_wavelength}_unitless'
      ),
  }
  clean_score = {
      'RRI': diagnostic_array('clean_dry_fit_score_unitless'),
      'IRI': diagnostic_array('clean_dry_fit_score_unitless'),
      'Kappa': diagnostic_array(f'clean_wet_fit_score_{wet_wavelength}_unitless'),
  }
  clean_accepted_count = {
      'RRI': diagnostic_array(
          'clean_dry_fit_accepted_candidate_count_unitless'
      ),
      'IRI': diagnostic_array(
          'clean_dry_fit_accepted_candidate_count_unitless'
      ),
      'Kappa': diagnostic_array(
          f'clean_wet_fit_accepted_candidate_count_{wet_wavelength}_unitless'
      ),
  }
  ssa_tolerance = diagnostic_array(
        'dry_fit_ssa_agreement_tolerance_unitless'
  )
  clean_ssa_tolerance = diagnostic_array(
        'clean_dry_fit_ssa_agreement_tolerance_unitless'
  )
  ssa_max_abs_residual = diagnostic_array(
        'dry_fit_ssa_agreement_max_abs_residual_unitless'
  )
  clean_ssa_max_abs_residual = diagnostic_array(
        'clean_dry_fit_ssa_agreement_max_abs_residual_unitless'
  )
  ssa_agreement_passed = (
        diagnostic_array('dry_fit_ssa_agreement_passed_unitless') == 1
  )
  clean_ssa_agreement_passed = (
        diagnostic_array('clean_dry_fit_ssa_agreement_passed_unitless') == 1
  )
  ssa_agreement_candidate_count = diagnostic_array(
        'dry_fit_ssa_agreement_candidate_count_unitless'
  )
  clean_ssa_agreement_candidate_count = diagnostic_array(
        'clean_dry_fit_ssa_agreement_candidate_count_unitless'
  )
  ssa_valid_channel_count = diagnostic_array(
        'dry_fit_ssa_valid_channel_count_unitless'
  )
  clean_ssa_valid_channel_count = diagnostic_array(
        'clean_dry_fit_ssa_valid_channel_count_unitless'
  )
  ssa_fallback_used = (
        diagnostic_array('dry_fit_ssa_fallback_used_unitless') == 1
  )
  clean_ssa_fallback_used = (
        diagnostic_array('clean_dry_fit_ssa_fallback_used_unitless') == 1
  )
  ssa_channel_residuals = {
        wavelength: diagnostic_array(
            f'dry_fit_ssa_residual_{wavelength}_unitless'
        )
        for wavelength in scattering_wavelengths
  }
  clean_ssa_channel_residuals = {
        wavelength: diagnostic_array(
            f'clean_dry_fit_ssa_residual_{wavelength}_unitless'
        )
        for wavelength in scattering_wavelengths
  }
  at_grid_edge = {
      'RRI': diagnostic_array('dry_fit_best_at_grid_edge_unitless') == 1,
      'IRI': diagnostic_array('dry_fit_best_at_grid_edge_unitless') == 1,
      'Kappa': diagnostic_array(
          f'wet_fit_best_at_grid_edge_{wet_wavelength}_unitless'
      ) == 1,
  }
  clean_at_grid_edge = {
      'RRI': diagnostic_array(
          'clean_dry_fit_best_at_grid_edge_unitless'
      ) == 1,
      'IRI': diagnostic_array(
          'clean_dry_fit_best_at_grid_edge_unitless'
      ) == 1,
      'Kappa': diagnostic_array(
          f'clean_wet_fit_best_at_grid_edge_{wet_wavelength}_unitless'
      ) == 1,
  }
  cri_attempt = diagnostic_array('attempt_flag_CRI_unitless')
  kappa_attempt = diagnostic_array('attempt_flag_kappa_unitless')

  clean_sca_primary = diagnostic_array(f'dry_sca_coef_{primary_sca_wavelength}')
  clean_abs_primary = diagnostic_array(f'dry_abs_coef_{primary_abs_wavelength}')
  clean_wet_sca_primary = diagnostic_array(f'wet_sca_coef_{wet_wavelength}')
  noisy_sca_primary = diagnostic_array(f'noisy_dry_sca_coef_{primary_sca_wavelength}')
  noisy_abs_primary = diagnostic_array(f'noisy_dry_abs_coef_{primary_abs_wavelength}')
  noisy_wet_sca_primary = diagnostic_array(f'noisy_wet_sca_coef_{wet_wavelength}')

  def absolute_fractional_change(noisy, clean):
      result = np.full(clean.shape, np.nan, dtype=float)
      np.divide(
          np.abs(noisy - clean), np.abs(clean), out=result,
          where=np.isfinite(noisy) & np.isfinite(clean) & (clean != 0),
      )
      return result

  relative_noise = {
      'dry_sca_primary': absolute_fractional_change(
          noisy_sca_primary, clean_sca_primary
      ),
      'dry_abs_primary': absolute_fractional_change(
          noisy_abs_primary, clean_abs_primary
      ),
      'wet_sca_primary': absolute_fractional_change(
          noisy_wet_sca_primary, clean_wet_sca_primary
      ),
  }
  all_optical_relative_noise = list(relative_noise.values())
  for wavelength in (scattering_wavelengths[0], scattering_wavelengths[2]):
      all_optical_relative_noise.append(absolute_fractional_change(
          diagnostic_array(f'noisy_dry_sca_coef_{wavelength}'),
          diagnostic_array(f'dry_sca_coef_{wavelength}'),
      ))
  for wavelength in (absorption_wavelengths[0], absorption_wavelengths[2]):
      all_optical_relative_noise.append(absolute_fractional_change(
          diagnostic_array(f'noisy_dry_abs_coef_{wavelength}'),
          diagnostic_array(f'dry_abs_coef_{wavelength}'),
      ))
  max_relative_noise = np.fmax.reduce(all_optical_relative_noise)

  diagnostics_path = (
      synthetic_retrieval_dir / "Synthetic_DataRetrievals_Retrieval_Diagnostics.csv"
  )
  diagnostic_columns = [
      'sample_index', 'parameter', 'truth', 'noisy_retrieval',
      'noisy_absolute_error', 'reported_grid_spread_uncertainty',
      'absolute_error_over_uncertainty', 'error_within_grid_spread',
      'clean_optical_retrieval', 'clean_optical_absolute_error',
      'clean_reported_grid_spread_uncertainty',
      'clean_error_within_grid_spread', 'noisy_minus_clean_absolute_error',
      'fit_score', 'clean_fit_score',
      'accepted_candidate_count', 'best_candidate_at_grid_edge',
      'clean_accepted_candidate_count', 'clean_best_candidate_at_grid_edge',
      'ssa_agreement_tolerance', 'ssa_max_abs_residual',
      'ssa_agreement_passed', 'ssa_agreement_candidate_count',
      'ssa_valid_channel_count', 'ssa_fallback_used',
      *[f'ssa_residual_{wavelength}' for wavelength in scattering_wavelengths],
      'clean_ssa_agreement_tolerance', 'clean_ssa_max_abs_residual',
      'clean_ssa_agreement_passed', 'clean_ssa_agreement_candidate_count',
      'clean_ssa_valid_channel_count', 'clean_ssa_fallback_used',
      *[f'clean_ssa_residual_{wavelength}' for wavelength in scattering_wavelengths],
      f'clean_dry_sca_{primary_sca_wavelength}_Mm-1',
      f'noisy_dry_sca_{primary_sca_wavelength}_Mm-1',
      f'dry_sca_{primary_sca_wavelength}_fractional_noise',
      f'clean_dry_abs_{primary_abs_wavelength}_Mm-1',
      f'noisy_dry_abs_{primary_abs_wavelength}_Mm-1',
      f'dry_abs_{primary_abs_wavelength}_fractional_noise',
      f'clean_wet_sca_{wet_wavelength}_Mm-1',
      f'noisy_wet_sca_{wet_wavelength}_Mm-1',
      f'wet_sca_{wet_wavelength}_fractional_noise', 'maximum_optical_fractional_noise',
      'cri_attempt_flag', 'kappa_attempt_flag',
  ]
  absolute_error = {
      name: np.abs(noisy_estimate[name] - truth[name])
      for name in truth
  }
  clean_absolute_error = {
      name: np.abs(clean_estimate[name] - truth[name])
      for name in truth
  }
  with open(diagnostics_path, 'w', newline='') as diagnostic_file:
      writer = csv.writer(diagnostic_file)
      writer.writerow(diagnostic_columns)
      for parameter in ('RRI', 'IRI', 'Kappa'):
          for index in range(len(truth[parameter])):
              err = absolute_error[parameter][index]
              unc = uncertainty[parameter][index]
              clean_err = clean_absolute_error[parameter][index]
              writer.writerow([
                  index, parameter, truth[parameter][index],
                  noisy_estimate[parameter][index], err, unc,
                  err / unc if np.isfinite(err) and np.isfinite(unc)
                  and unc > 0 else np.nan,
                  bool(err <= unc) if np.isfinite(err) and np.isfinite(unc)
                  else '',
                  clean_estimate[parameter][index], clean_err,
                  clean_uncertainty[parameter][index],
                  bool(clean_err <= clean_uncertainty[parameter][index])
                  if np.isfinite(clean_err)
                  and np.isfinite(clean_uncertainty[parameter][index]) else '',
                  err - clean_err if np.isfinite(err) and np.isfinite(clean_err)
                  else np.nan,
                  score[parameter][index], clean_score[parameter][index],
                  accepted_count[parameter][index], at_grid_edge[parameter][index],
                  clean_accepted_count[parameter][index],
                  clean_at_grid_edge[parameter][index],
                  ssa_tolerance[index], ssa_max_abs_residual[index],
                  ssa_agreement_passed[index],
                  ssa_agreement_candidate_count[index],
                  ssa_valid_channel_count[index], ssa_fallback_used[index],
                  *[ssa_channel_residuals[wavelength][index] for wavelength in scattering_wavelengths],
                  clean_ssa_tolerance[index],
                  clean_ssa_max_abs_residual[index],
                  clean_ssa_agreement_passed[index],
                  clean_ssa_agreement_candidate_count[index],
                  clean_ssa_valid_channel_count[index],
                  clean_ssa_fallback_used[index],
                  *[clean_ssa_channel_residuals[wavelength][index] for wavelength in scattering_wavelengths],
                  clean_sca_primary[index], noisy_sca_primary[index],
                  relative_noise['dry_sca_primary'][index], clean_abs_primary[index],
                  noisy_abs_primary[index], relative_noise['dry_abs_primary'][index],
                  clean_wet_sca_primary[index], noisy_wet_sca_primary[index],
                  relative_noise['wet_sca_primary'][index],
                  max_relative_noise[index], cri_attempt[index],
                  kappa_attempt[index],
              ])

  summary_rows = []

  def summarize_group(parameter, group_name, group_mask):
      error = absolute_error[parameter]
      clean_error = clean_absolute_error[parameter]
      reported = uncertainty[parameter]
      valid = group_mask & np.isfinite(error)
      valid_paired = valid & np.isfinite(clean_error)
      valid_uncertainty = valid & np.isfinite(reported)
      clean_reported = clean_uncertainty[parameter]
      valid_clean_uncertainty = valid_paired & np.isfinite(clean_reported)
      valid_score = group_mask & np.isfinite(score[parameter])
      summary_rows.append([
          parameter, group_name, int(np.count_nonzero(group_mask)),
          int(np.count_nonzero(valid)),
          float(np.mean(error[valid_paired]))
          if np.any(valid_paired) else np.nan,
          float(np.median(error[valid])) if np.any(valid) else np.nan,
          float(np.percentile(error[valid], 95)) if np.any(valid) else np.nan,
          float(np.mean(clean_error[valid_paired]))
          if np.any(valid_paired) else np.nan,
          float(np.median(reported[valid_uncertainty]))
          if np.any(valid_uncertainty) else np.nan,
          float(np.mean(error[valid_uncertainty] <= reported[valid_uncertainty]))
          if np.any(valid_uncertainty) else np.nan,
          float(np.mean(at_grid_edge[parameter][valid]))
          if np.any(valid) else np.nan,
          float(np.median(score[parameter][valid_score]))
          if np.any(valid_score) else np.nan,
          float(np.median(accepted_count[parameter][valid_score]))
          if np.any(valid_score) else np.nan,
          float(np.median(clean_sca_primary[group_mask]))
          if np.any(group_mask) else np.nan,
          float(np.median(max_relative_noise[group_mask]))
          if np.any(np.isfinite(max_relative_noise[group_mask])) else np.nan,
          int(np.count_nonzero(valid_paired)),
          float(np.median(clean_reported[valid_clean_uncertainty]))
          if np.any(valid_clean_uncertainty) else np.nan,
          float(np.mean(
              clean_error[valid_clean_uncertainty]
              <= clean_reported[valid_clean_uncertainty]
          )) if np.any(valid_clean_uncertainty) else np.nan,
          float(np.mean(error[valid])) if np.any(valid) else np.nan,
          float(np.mean(ssa_agreement_passed[
              group_mask & (ssa_valid_channel_count > 0)
              & (cri_attempt > 0)
          ])) if np.any(
              group_mask & (ssa_valid_channel_count > 0) & (cri_attempt > 0)
          ) else np.nan,
          float(np.mean(ssa_fallback_used[
              group_mask & np.isfinite(noisy_estimate[parameter])
          ])) if np.any(
              group_mask & np.isfinite(noisy_estimate[parameter])
          ) else np.nan,
          float(np.mean(clean_ssa_agreement_passed[
              group_mask & (clean_ssa_valid_channel_count > 0)
              & np.isfinite(clean_score[parameter])
          ])) if np.any(
              group_mask & (clean_ssa_valid_channel_count > 0)
              & np.isfinite(clean_score[parameter])
          ) else np.nan,
          float(np.mean(clean_ssa_fallback_used[
              group_mask & np.isfinite(clean_estimate[parameter])
          ])) if np.any(
              group_mask & np.isfinite(clean_estimate[parameter])
          ) else np.nan,
      ])

  for parameter in ('RRI', 'IRI'):
      summarize_group(parameter, 'all_successful_retrievals', np.ones(
          len(truth[parameter]), dtype=bool
      ))
  summarize_group('Kappa', 'all_successful_retrievals', np.ones(
      len(truth['Kappa']), dtype=bool
  ))

  iri_success = (cri_attempt == 2) & np.isfinite(clean_sca_primary)
  iri_signal_edges = np.quantile(
      clean_sca_primary[iri_success], [0, 0.25, 0.5, 0.75, 1]
  )
  iri_signal_group = np.digitize(
      clean_sca_primary, iri_signal_edges[1:-1], right=True
  )
  for quartile in range(4):
      summarize_group(
          'IRI', f'dry_scattering_quartile_{quartile + 1}',
          iri_success & (iri_signal_group == quartile),
      )

  kappa_edges = np.arange(0, 1.401, 0.2)
  for lower, upper in zip(kappa_edges[:-1], kappa_edges[1:]):
      summarize_group(
          'Kappa', f'true_kappa_{lower:.1f}_to_{upper:.1f}',
          (truth['Kappa'] >= lower) & (truth['Kappa'] < upper),
      )

  for parameter, attempt in (
      ('RRI', cri_attempt), ('IRI', cri_attempt), ('Kappa', kappa_attempt)
  ):
      success = attempt == 2
      for edge_value, label in ((False, 'interior'), (True, 'grid_edge')):
          summarize_group(
              parameter, f'best_candidate_{label}',
              success & (at_grid_edge[parameter] == edge_value),
          )
      for lower, upper, label in (
          (0, 0.25, 'score_below_0.25'),
          (0.25, 0.5, 'score_0.25_to_0.5'),
          (0.5, 1, 'score_0.5_to_1'),
          (1, np.inf, 'score_above_1'),
      ):
          summarize_group(
              parameter, label,
              (attempt > 0) & (score[parameter] >= lower)
              & (score[parameter] < upper),
          )

  optical_measurements = [
      noisy_sca_primary, noisy_abs_primary, noisy_wet_sca_primary,
      diagnostic_array(f'noisy_dry_sca_coef_{scattering_wavelengths[0]}'),
      diagnostic_array(f'noisy_dry_sca_coef_{scattering_wavelengths[2]}'),
      diagnostic_array(f'noisy_dry_abs_coef_{absorption_wavelengths[0]}'),
      diagnostic_array(f'noisy_dry_abs_coef_{absorption_wavelengths[2]}'),
  ]
  any_negative_optical = np.any(
      np.vstack(optical_measurements) < 0, axis=0
  )
  negative_dry_scattering = (
      (noisy_sca_primary < 0)
      | (diagnostic_array(f'noisy_dry_sca_coef_{scattering_wavelengths[0]}') < 0)
      | (diagnostic_array(f'noisy_dry_sca_coef_{scattering_wavelengths[2]}') < 0)
  )
  failure_rows = []
  for group_name, group_mask in (
      ('any_optical_channel_negative', any_negative_optical),
      ('no_optical_channel_negative', ~any_negative_optical),
      ('dry_scattering_channel_negative', negative_dry_scattering),
      ('no_dry_scattering_channel_negative', ~negative_dry_scattering),
  ):
      n_group = int(np.count_nonzero(group_mask))
      failure_rows.append([
          group_name, n_group,
          float(np.mean(cri_attempt[group_mask] == 2))
          if n_group else np.nan,
          float(np.mean(cri_attempt[group_mask] == 1))
          if n_group else np.nan,
          float(np.mean(kappa_attempt[group_mask] == 2))
          if n_group else np.nan,
      ])

  summary_path = synthetic_retrieval_dir / "Synthetic_DataRetrievals_Retrieval_Diagnostics_Summary.csv"
  with open(summary_path, 'w', newline='') as summary_file:
      writer = csv.writer(summary_file)
      writer.writerow([
          'parameter', 'group', 'sample_count', 'retrieval_count',
          'paired_noisy_MAE', 'noisy_median_absolute_error',
          'noisy_p95_absolute_error', 'clean_optical_MAE',
          'median_reported_grid_spread_uncertainty',
          'fraction_error_within_reported_grid_spread',
          'grid_edge_fraction', 'median_fit_score',
          'median_accepted_candidate_count',
          f'median_clean_dry_sca_{primary_sca_wavelength}_Mm-1',
          'median_maximum_optical_fractional_noise', 'paired_retrieval_count',
          'clean_median_reported_grid_spread_uncertainty',
          'clean_fraction_error_within_reported_grid_spread',
          'noisy_MAE_all_successful_retrievals',
          'ssa_agreement_pass_fraction',
          'noisy_ssa_fallback_fraction',
          'clean_ssa_agreement_pass_fraction',
          'clean_ssa_fallback_fraction',
      ])
      writer.writerows(summary_rows)
      writer.writerow([])
      writer.writerow([
          'negative_measurement_group', 'sample_count',
          'cri_retrieval_success_fraction', 'cri_retrieval_failure_fraction',
          'kappa_retrieval_success_fraction',
      ])
      writer.writerows(failure_rows)

  figure, axes = plt.subplots(2, 2, figsize=(13, 9))
  quartile_labels = [f'Q{i}' for i in range(1, 5)]
  iri_rows = [
      row for row in summary_rows
      if row[0] == 'IRI' and row[1].startswith('dry_scattering_quartile_')
  ]
  x = np.arange(4)
  axes[0, 0].plot(
      x, [row[4] for row in iri_rows], 'o-', label='Noisy optical retrieval'
  )
  axes[0, 0].plot(
      x, [row[7] for row in iri_rows], 's--',
      label='Clean optical control',
  )
  axes[0, 0].plot(
      x, [row[8] for row in iri_rows], '^:', label='Reported grid spread'
  )
  axes[0, 0].set_xticks(x, quartile_labels)
  axes[0, 0].set_xlabel('Clean dry scattering signal quartile')
  axes[0, 0].set_ylabel('IRI absolute error or grid spread')
  axes[0, 0].set_title('IRI error decreases with scattering signal')
  axes[0, 0].legend(fontsize=8)

  kappa_rows = [
      row for row in summary_rows
      if row[0] == 'Kappa' and row[1].startswith('true_kappa_')
  ]
  kappa_labels = [row[1].replace('true_kappa_', '') for row in kappa_rows]
  x_kappa = np.arange(len(kappa_rows))
  axes[0, 1].plot(
      x_kappa, [row[4] for row in kappa_rows], 'o-',
      label='Noisy optical retrieval',
  )
  axes[0, 1].plot(
      x_kappa, [row[7] for row in kappa_rows], 's--',
      label='Clean optical control',
  )
  axes[0, 1].plot(
      x_kappa, [row[8] for row in kappa_rows], '^:',
      label='Reported grid spread',
  )
  axes[0, 1].set_xticks(x_kappa, kappa_labels, rotation=45, ha='right')
  axes[0, 1].set_xlabel('True κ range')
  axes[0, 1].set_ylabel('Kappa absolute error or grid spread')
  axes[0, 1].set_title('κ error increases toward high true κ')
  axes[0, 1].legend(fontsize=8)

  edge_parameters = ('RRI', 'IRI', 'Kappa')
  edge_x = np.arange(len(edge_parameters))
  edge_width = 0.35
  for offset, label, statistic in (
      (-edge_width / 2, 'Interior', 'best_candidate_interior'),
      (edge_width / 2, 'Grid edge', 'best_candidate_grid_edge'),
  ):
      selected = [
          next((row for row in summary_rows
                if row[0] == parameter and row[1] == statistic), None)
          for parameter in edge_parameters
      ]
      axes[1, 0].bar(
          edge_x + offset,
          [row[4] if row is not None else np.nan for row in selected],
          edge_width, label=label,
      )
  axes[1, 0].set_xticks(edge_x, edge_parameters)
  axes[1, 0].set_ylabel('Mean absolute retrieval error')
  axes[1, 0].set_title('Error by selected candidate grid boundary')
  axes[1, 0].legend()

  negative_labels = [
      'Any optical\nchannel < 0', 'All optical\nchannels >= 0',
      'Dry scattering\nchannel < 0', 'All dry scattering\nchannels >= 0',
  ]
  axes[1, 1].bar(
      np.arange(len(failure_rows)),
      [row[3] for row in failure_rows],
      label='CRI failure fraction',
  )
  axes[1, 1].set_xticks(np.arange(len(negative_labels)), negative_labels)
  axes[1, 1].set_ylabel('Fraction of CRI attempts that failed')
  axes[1, 1].set_title('Negative noisy measurements and retrieval failure')
  figure.tight_layout()
  figure.savefig(synthetic_retrieval_dir / "Synthetic_DataRetrievals_Retrieval_Diagnostics.png", dpi=300)
  plt.close(figure)

  IRI_m = np.squeeze(grabvalues(OP_Dictionary,'synthetic_IRI')[0]).reshape(1,-1)
  RRI_m = np.squeeze(grabvalues(OP_Dictionary,'synthetic_RRI')[0]).reshape(1,-1)
  kappa_m = np.squeeze(grabvalues(OP_Dictionary,'synthetic_kappa')[0]).reshape(1,-1)
  x2 = np.vstack((RRI_m,IRI_m,kappa_m,fRH))   

  y2 = np.vstack((RRI,IRI,kappa,Cal_fRH))
  stats_y2 = Stats_Code.Survey(y2,prctile)
  print(len(kappa)) 

  dpg = grabvalues(OP_Dictionary,'synthetic_dpg')[0]
  SD = grabvalues(OP_Dictionary,'noisy_SD_Bin')
  sd1 = np.zeros((len(dpg),len(SD[0])))
  print(len(SD[0]))
  for i1 in range(len(SD)):
    sd1[i1,:] = SD[i1]  
  

  i0 = 1  # index used to skip header row
  G = open(internal_stats_path, 'r')
  g = G.read().splitlines()  # read .csv
  hdrs = g[0].split(',')  # define headers
  sdfm = np.empty((len(g) - 1, len(hdrs))) # create empty array to be filled iteratively
  sdfm[:] = np.nan
  for i1 in range(len(g) - 1):
      sdfm[i1, :] = np.array(list(eval(g[i0]))) # split string into array and define as number array
      i0 += 1 

  D_grd = {}
  D_grd["dpg"] = np.logspace(0,4, num=64, endpoint=True, base=10.0)
  D_grd["lbls"] = np.logspace(0,4,5, base=10.0) 

  prctile = [10,50,90]
  stats_sd = Stats_Code.Survey(sd1,prctile)
  pltidx = np.zeros((len(wvl),2)).astype(int)
  j1 = 0
  j2 = 0
  for i1 in range(len(wvl)):
   if i1 < 3:
     pltidx[i1,:] = [j1,j2]
     j1 = j1 + 1
   elif i1 == 3:
     j1 = 0
     j2 = 1
     pltidx[i1,:] = [j1,j2]
   else:
     j1 = j1 + 1
     pltidx[i1,:] = [j1,j2] 

  ttl = ["Dry Scattering", "Dry Absorption"]
  FIGLBLS = np.array([["(a)","(b)"],["(c)","(d)"],["(e)","(f)"]])
  rcParams['figure.figsize'] = 7.5, 10
  fig,ax2=plt.subplots(3, 2) # create figure and subplot  

  xymax = np.array([200,50])#
  bounds = bds1[0,:]
  lenbnds = len(bounds)
  boundsLbs = bounds.astype(str)
  boundsLbs[lenbnds-2] = f">{boundsLbs[lenbnds-2]}"
  boundsLbs[lenbnds-1] = ""
  norm = mpl.colors.BoundaryNorm(bounds, cmap.N)#
  stats_dict = np.zeros((len(wvl)+9,71))  

  i0 = 0
  for i1 in range(len(wvl)):
   # Create heatmap
   if i1 < 3:
     x = x0[0][f'{dry_wvl["sca"][i1]}']
     y = y0[0][f'{dry_wvl["sca"][i1]}']
   else:
     x = x0[1][f'{dry_wvl["abs"][i1-3]}']
     y = y0[1][f'{dry_wvl["abs"][i1-3]}']  #
   idx = np.where((np.logical_not(np.isnan(y)))&(np.logical_not(np.isnan(x))))[0]
   Npt = len((y[idx]))  
   
   x = x[idx]
   y = y[idx]
   #x = x[y>0]
   #y = y[y>0]  
   prctile = [0,10,50,68,90,95,100]
   stats_dict[i0,:] = np.hstack((wvl[i1],Stats_Code.Comparison(x,y,prctile),Npt00,Npt01+Npt02,Npt02))
   i0 += 1   #
  #  y = list(itertools.chain(*y))
  #  x = list(itertools.chain(*x))  #
   H, xedges, yedges = np.histogram2d(x, y, bins=(64,64),range=([[0, xymax[pltidx[i1,1]]], [0, xymax[pltidx[i1,1]]]]))
   H = H.T
   X, Y = np.meshgrid(xedges, yedges)
   # Plot heatmap
  #  im = ax2[pltidx[i1,0],pltidx[i1,1]].pcolormesh(X,Y,np.where(H == 0, np.nan, H), cmap=cmap, vmin=1, vmax=100)
   im = ax2[pltidx[i1,0],pltidx[i1,1]].pcolormesh(X,Y,H, cmap=cmap, norm=norm)
   ax2[pltidx[i1,0],pltidx[i1,1]].set_facecolor(gry)
   if i1 < 3: 
     ax2[pltidx[i1,0],pltidx[i1,1]].set_ylabel("synthetic", fontsize=fs) # set yaxis label   
   if pltidx[i1,0] == 0:
     ax2[pltidx[i1,0],pltidx[i1,1]].set_title("%s\n(Mm$^{-1}$)"%(ttl[pltidx[i1,1]]), fontsize=fs) #set title as flight date.
   elif pltidx[i1,0] == 2:
     ax2[pltidx[i1,0],pltidx[i1,1]].set_xlabel("ISARA-derived", fontsize=fs) # set xaxis label 
   ax2[pltidx[i1,0],pltidx[i1,1]].set_ylim(0,xymax[pltidx[i1,1]]) # cut y-axis off at zero   
   ax2[pltidx[i1,0],pltidx[i1,1]].set_xlim(0,xymax[pltidx[i1,1]])    
   # set the line widths of the axes
   for axis in ['top','bottom','left','right']:
       ax2[pltidx[i1,0],pltidx[i1,1]].spines[axis].set_linewidth(1.5)     
   ax2[pltidx[i1,0],pltidx[i1,1]].tick_params(direction='inout', length=8, width=lw) # set inside facing ticks, ticklength, and tick line width
   ax2[pltidx[i1,0],pltidx[i1,1]].tick_params(axis='both', labelsize=fs, rotation=0)  
   for label in ax2[pltidx[i1,0],pltidx[i1,1]].get_xticklabels():
       label.set_horizontalalignment('center')
   at = AnchoredText(FIGLBLS[pltidx[i1,0],pltidx[i1,1]], prop=dict(size=fs), frameon=False, loc='upper left')
   ax2[pltidx[i1,0],pltidx[i1,1]].add_artist(at)
   ytks = ax2[pltidx[i1,0],pltidx[i1,1]].get_yticks()
   ytklbls = ["%i"%ix for ix in ytks]
   xtklbls = ["%i"%ix for ix in ytks]
   xtklbls[0] = ""
   ax2[pltidx[i1,0],pltidx[i1,1]].set_xticks(ytks, xtklbls) 
   ax2[pltidx[i1,0],pltidx[i1,1]].set_yticks(ytks, ytklbls) 
   ax2[pltidx[i1,0],pltidx[i1,1]].plot(ytks,ytks,'--',color='xkcd:fuchsia',lw=lw)  
   Stats_Code.AddRegressionConfidenceBand(
    ax2[pltidx[i1,0],pltidx[i1,1]], x, y, show_legend=i1 == 0
   )
  # display and save figure using the *.ict data filename
  plt.subplots_adjust(bottom=0.1, right=0.77, top=0.9)
  cax = plt.axes([0.8, 0.1, 0.055, 0.8])
  #cbar = plt.colorbar(im,cax=cax,ticks=np.hstack((1, range(10, 100, 10))))
  cbar =  plt.colorbar(im,cax=cax,cmap=cmap, norm=norm,boundaries=bounds,ticks=bounds,format='%1i')
  cbar.set_ticklabels(boundsLbs) 
  cbar.ax.tick_params(length=8, width=lw, which="major")
  cbar.outline.set_linewidth(lw)
  #cbar.ax.get_yaxis().set_ticks([])
  #for j, lab in enumerate(['0','$1$','$10$','$20$','$40$','$50$','$60$','$70$','$80$','$90$','$>100$']):
  cbar.set_label('count',labelpad=-10)        
  plt.savefig(synthetic_retrieval_dir / "Synthetic_DataRetrievals_1to1_dry", dpi=300)
  plt.close() # # 

  bounds = bds2[0,:]
  lenbnds = len(bounds)
  boundsLbs = bounds.astype(str)
  boundsLbs[lenbnds-2] = f">{boundsLbs[lenbnds-2]}"
  boundsLbs[lenbnds-1] = ""
  norm = mpl.colors.BoundaryNorm(bounds, cmap.N)#
  rcParams['figure.figsize'] = 5, 10
  fig,ax2=plt.subplots(3, 1) # create figure and subplot
  #xymax = np.array([np.nanmax(np.vstack((Cal_SSA,SSA))),
  #                  np.nanmax(np.vstack((Cal_SSA,SSA)))])
  #fig,ax2=plt.subplots(1, 1) # create figure and subplot
  FIGLBLS = ["(a)","(b)","(c)"]
  ttl = "SSA"
  ws = scattering_wavelengths
  xymin = 0.6  
  xymax = 1.00
   #xymax = 150
  for i2 in [0,1,2]:
   # Create heatmap
   x = SSA[f'{dry_wvl["sca"][i2]}']
   y = Cal_SSA[f'{dry_wvl["sca"][i2]}'] #
   idx = np.where((np.logical_not(np.isnan(y)))&(np.logical_not(np.isnan(x))))[0]
   Npt = len((y[idx]))  
   x = x[idx]
   y = y[idx]
   stats_dict[i0,:] = np.hstack((ws[i2],Stats_Code.Comparison(x,y,prctile),Npt00,Npt01+Npt02,Npt02))
   i0 += 1
   H, xedges, yedges = np.histogram2d(x, y, bins=(64,64),range=([[xymin, xymax], [xymin, xymax]]))
   H = H.T
   X, Y = np.meshgrid(xedges, yedges)
   # Plot heatmap
   im = ax2[i2].pcolormesh(X,Y,H, cmap=cmap, norm=norm)
   ax2[i2].set_facecolor(gry)
   if i2 == 2:
     ax2[i2].set_xlabel("ISARA-derived", fontsize=fs) # set xaxis label 
   if i1 == 1:
     ax2[i2].set_title(f'{ttl}', fontsize=fs) #set title as flight date.
   ax2[i2].set_ylabel("synthetic", fontsize=fs) # set yaxis label   
   ax2[i2].set_ylim(xymin,xymax) # cut y-axis off at zero   
   ax2[i2].set_xlim(xymin,xymax)    
   # set the line widths of the axes
   for axis in ['top','bottom','left','right']:
       ax2[i2].spines[axis].set_linewidth(1.5)     
   ax2[i2].tick_params(direction='inout', length=8, width=lw) # set inside facing ticks, ticklength, and tick line width
   ax2[i2].tick_params(axis='both', labelsize=fs, rotation=0)  
   for label in ax2[i2].get_xticklabels():
       label.set_horizontalalignment('center')
   #display and save figure using the *.ict data filename 
   at = AnchoredText(FIGLBLS[i2], prop=dict(size=fs), frameon=False, loc='upper left')
   ax2[i2].add_artist(at)
   ytks = ax2[i2].get_yticks()
   ytklbls = ["%0.2f"%ix for ix in ytks]
   xtklbls = ["%0.2f"%ix for ix in ytks]
   xtklbls[0] = ""
   ax2[i2].set_xticks(ytks, xtklbls)
   ax2[i2].set_yticks(ytks, ytklbls)
   ax2[i2].plot(ytks,ytks,'--',color='xkcd:fuchsia',lw=1.5)   
   Stats_Code.AddRegressionConfidenceBand(ax2[i2], x, y, show_legend=i2 == 0)
  plt.subplots_adjust(left=0.16, bottom=0.1, right=0.725, top=0.9)
  cax = plt.axes([0.775, 0.1, 0.055, 0.8])
  cbar =  plt.colorbar(im,cax=cax,cmap=cmap, norm=norm,boundaries=bounds,ticks=bounds,format='%1i')
  cbar.set_ticklabels(boundsLbs) 
  cbar.outline.set_linewidth(1.5)
  cbar.ax.tick_params(length=8, width=lw, which="major")
  cbar.set_label('count',labelpad=-10)
  plt.savefig(synthetic_retrieval_dir / "Synthetic_DataRetrievals_1to1_SSA", dpi=300)

  dattype = ["%i","%0.1f"]
  xymin = np.array([0,1])   
  xymax_ary = np.array([500,10])
  bounds = bds3[0,:]
  lenbnds = len(bounds)
  boundsLbs = bounds.astype(str)
  boundsLbs[lenbnds-2] = f">{boundsLbs[lenbnds-2]}"
  boundsLbs[lenbnds-1] = ""
  norm = mpl.colors.BoundaryNorm(bounds, cmap.N)#
  ttl = ["Wet Scattering (Mm$^{-1}$)","f(RH)"]
  rcParams['figure.figsize'] = 5, 7.5
  fig,ax2=plt.subplots(2, 1) # create figure and subplot
  #xymax = np.array([np.nanmax(np.vstack((Cal_SSA,SSA))),
  #                  np.nanmax(np.vstack((Cal_SSA,SSA)))])
  #fig,ax2=plt.subplots(1, 1) # create figure and subplot
  FIGLBLS = ["(a)","(b)"]
  for i2 in x1:
    # Create heatmap
    x = x1[i2]
    y = y1[i2]
    idx = np.where((np.logical_not(np.isnan(y)))&(np.logical_not(np.isnan(x))))[0]
    x = x[idx]
    y = y[idx]  
    x = x[y>0]
    y = y[y>0]  
    stats_dict[i0,:] = np.hstack((ws[i2],Stats_Code.Comparison(x,y,prctile),Npt10,Npt11+Npt12,Npt12))
    i0 += 1 
    #xymax = np.nanmax(np.vstack((x,y)))
    xymax = xymax_ary[i2]
  #  y = list(itertools.chain(*y))
  #  x = list(itertools.chain(*x))
    H, xedges, yedges = np.histogram2d(x, y, bins=(64,64),range=([[xymin[i2], xymax], [xymin[i2], xymax]]))
    H = H.T
    X, Y = np.meshgrid(xedges, yedges)
    # Plot heatmap
    im = ax2[i2].pcolormesh(X,Y,H, cmap=cmap, norm=norm)
    ax2[i2].set_facecolor(gry)  
    if i2 == 1:
      ax2[i2].set_xlabel("ISARA-derived", fontsize=fs) # set xaxis label 
    ax2[i2].set_title(f'{ttl[i2]}', fontsize=fs) #set title as flight date.
    ax2[i2].set_ylabel("measured", fontsize=fs) # set yaxis label   
    ax2[i2].set_ylim(xymin[i2],xymax) # cut y-axis off at zero   
    ax2[i2].set_xlim(xymin[i2],xymax)    
    # set the line widths of the axes
    for axis in ['top','bottom','left','right']:
        ax2[i2].spines[axis].set_linewidth(lw)     
    ax2[i2].tick_params(direction='inout', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
    ax2[i2].tick_params(axis='both', labelsize=fs, rotation=0)  
    for label in ax2[i2].get_xticklabels():
        label.set_horizontalalignment('center')
    #display and save figure using the *.ict data filename 
    at = AnchoredText(FIGLBLS[i2], prop=dict(size=fs), frameon=False, loc='upper left')
    ax2[i2].add_artist(at)
    ytks = ax2[i2].get_yticks()
    ytklbls = [dattype[i2]%ix for ix in ytks]
    xtklbls = [dattype[i2]%ix for ix in ytks]
    xtklbls[0] = ""
    ax2[i2].set_xticks(ytks, xtklbls)
    ax2[i2].set_yticks(ytks, ytklbls)
    ax2[i2].plot(ytks,ytks,'--',color='xkcd:fuchsia',lw=lw)   
    Stats_Code.AddRegressionConfidenceBand(ax2[i2], x, y, show_legend=i2 == 0)
  plt.subplots_adjust(left=0.16, bottom=0.08, right=0.725, top=0.92, wspace = 0.3, hspace = 0.3)
  cax = plt.axes([0.775, 0.08, 0.055, 0.84])
  cbar =  plt.colorbar(im,cax=cax,cmap=cmap, norm=norm,boundaries=bounds,ticks=bounds,format='%1i')
  cbar.set_ticklabels(boundsLbs) 
  cbar.outline.set_linewidth(1.5)
  cbar.ax.tick_params(length=8, width=2, which="major")
  cbar.set_label('count',labelpad=-10)
  plt.savefig(synthetic_retrieval_dir / "Synthetic_DataRetrievals_1to1_amb", dpi=300)
  plt.close() # 

  bounds = bds2[0,:]
  lenbnds = len(bounds)
  boundsLbs = bounds.astype(str)
  boundsLbs[lenbnds-2] = f">{boundsLbs[lenbnds-2]}"
  boundsLbs[lenbnds-1] = ""
  norm = mpl.colors.BoundaryNorm(bounds, cmap.N)#
  rcParams['figure.figsize'] = 5, 7.5
  fig,ax2=plt.subplots(2, 1) # create figure and subplot
  #xymax = np.array([np.nanmax(np.vstack((Cal_SSA,SSA))),
  #                  np.nanmax(np.vstack((Cal_SSA,SSA)))])
  #fig,ax2=plt.subplots(1, 1) # create figure and subplot
  FIGLBLS = ["(a)","(b)"]
  ttl = ["IRI",r"$\kappa$"]  #
  xymin = [0,0]
  xymax = [0.08,1.4]
  i2 = 0
  for i3 in [1,2]:
    # Create heatmap
    x = x2[i3,:]
    y = y2[i3,:]
    Npt = len(y[np.where(np.logical_not(np.isnan(y)))[0]])  
    idx = np.where((np.logical_not(np.isnan(y)))&(np.logical_not(np.isnan(x))))[0]
    x = x[idx]
    y = y[idx]
    H, xedges, yedges = np.histogram2d(x, y, bins=(64,64),range=([[xymin[i2], xymax[i2]], [xymin[i2], xymax[i2]]]))
    H = H.T
    X, Y = np.meshgrid(xedges, yedges)
    # Plot heatmap
    im = ax2[i2].pcolormesh(X,Y,H, cmap=cmap, norm=norm)
    ax2[i2].set_facecolor(gry)
    if i2 == 2:
      ax2[i2].set_xlabel("ISARA-derived", fontsize=fs) # set xaxis label 
    ax2[i2].set_title(f'{ttl[i2]}', fontsize=fs+4) #set title as flight date.
    ax2[i2].set_ylabel("synthetic", fontsize=fs) # set yaxis label   
    ax2[i2].set_ylim(xymin[i2],xymax[i2]) # cut y-axis off at zero   
    ax2[i2].set_xlim(xymin[i2],xymax[i2])    
    # set the line widths of the axes
    for axis in ['top','bottom','left','right']:
        ax2[i2].spines[axis].set_linewidth(1.5)     
    ax2[i2].tick_params(direction='inout', length=8, width=lw) # set inside facing ticks, ticklength, and tick line width
    ax2[i2].tick_params(axis='both', labelsize=fs, rotation=0)  
    for label in ax2[i2].get_xticklabels():
        label.set_horizontalalignment('center')
    #display and save figure using the *.ict data filename 
    at = AnchoredText(FIGLBLS[i2], prop=dict(size=fs), frameon=False, loc='upper left')
    ax2[i2].add_artist(at)
    ytks = ax2[i2].get_yticks()
    ytklbls = ["%0.2f"%ix for ix in ytks]
    xtklbls = ["%0.2f"%ix for ix in ytks]
    xtklbls[0] = ""
    ax2[i2].set_xticks(ytks, xtklbls)
    ax2[i2].set_yticks(ytks, ytklbls)
    ax2[i2].plot(ytks,ytks,'--',color='xkcd:fuchsia',lw=2)   
    Stats_Code.AddRegressionConfidenceBand(ax2[i2], x, y, show_legend=i2 == 0)
    i2 += 1
  plt.subplots_adjust(left=0.16, bottom=0.1, right=0.72, top=0.9)
  cax = plt.axes([0.775, 0.1, 0.055, 0.8])
  cbar =  plt.colorbar(im,cax=cax,cmap=cmap, norm=norm,boundaries=bounds,ticks=bounds,format='%1i')
  cbar.set_ticklabels(boundsLbs) 
  cbar.outline.set_linewidth(1.5)
  cbar.ax.tick_params(length=8, width=lw, which="major")
  cbar.set_label('count',labelpad=-10)
  plt.savefig(synthetic_retrieval_dir / "Synthetic_DataRetrievals_1to1_KappaIRI", dpi=300)
  plt.close() # #
  for i2 in [0,1,2,3]:
    x = x2[i2,:]
    y = y2[i2,:]
    Npt = len(y[np.where(np.logical_not(np.isnan(y)))[0]])  
    idx = np.where((np.logical_not(np.isnan(y)))&(np.logical_not(np.isnan(x))))[0]
    x = x[idx]
    y = y[idx]
    stats_dict[i0,:] = np.hstack((wet_wavelength,Stats_Code.Comparison(x,y,prctile),Npt10,Npt11+Npt12,Npt12))
    i0 += 1 

  cols = ['param','Dry_Scattering', 'Dry_Scattering', 'Dry_Scattering', 'Dry_Absorption', 
         'Dry_Absorption', 'Dry_Absorption', 'Dry_SSA', 'Dry_SSA', 'Dry_SSA', 'Amb_Extinction', 'Amb_SSA','Dry_RRI','Dry_IRI','Kappa','f(RH)']
  colnames = ','.join(str(e) for e in cols)
  rows = np.hstack(('wavelength_nm','R','log10_p-value',prctile_lst_b,'mean_b','stdev_b',prctile_lst_ab,'mean_ab','stdev_ab',
                         prctile_lst_rb,'mean_rb','stdev_rb',prctile_lst_arb, 'mean_arb','stdev_arb','NMAD','MAD','NRMSD','RMSD',prctile_lst_x,'mean_x','stdev_x',
                          prctile_lst_y,'mean_y','stdev_y','MoranI','MoranEI','MoranI_znorm','MoranI_pnorm',
                          'MoranI_zrand','MoranI_prand','count','not_enough_measurements','total_attempts','successful_retrievals'))
  str_data = np.char.mod("%10.6f", stats_dict.T)
  str_data= np.column_stack((rows,str_data))
  output_filename = synthetic_retrieval_dir / "Synthetic_DataRetrievals_1to1_stats.csv"

  with open(output_filename, 'w') as f:
     np.savetxt(f, str_data, delimiter=', ', fmt='%s', header=colnames)  #  

  rcParams['figure.figsize'] = 4.75, 5
  FIGLBLS = ["(a)","(b)"]
  fig,ax2=plt.subplots(2, 1) # create figure and subplot
  x = dpg*1000
  x_min_max = np.array([x[0],x[-1]])
  Y100 = stats_sd[2,:]
  Y0 = stats_sd[0,:]
  Ymean = stats_sd[3,:]
  y_min_max = np.array([0.1,10**7])  
  #y_min_max = np.array([np.nanmin(Y0[Y0>0]),np.nanmax(Y100[Y100>0])])
  ax2[0].plot(x,Y100,'--r',lw=2)
  ax2[0].plot(x,Ymean,'-k',lw=2) 
  ax2[0].plot(x,Y0,'--r',lw=2)
  ax2[0].fill_between(x, Y100, Ymean, color='green',alpha=0.5) 
  ax2[0].fill_between(x, Ymean, Y0, color='green',alpha=0.5)     
  ax2[0].set_ylabel(r"$\dfrac{{\rm d}N}{{\rm d} \log D} \ (\rm cm^{-3})$") #,,fontsize=40font='serif',fontname="Times New Roman"
  #ax2[0].set_xlabel(r"Dry $D$ (nm)") 
  ax2[0].set_xscale("log")
  ax2[0].set_yscale("log")      
  ax2[0].set_ylim(y_min_max[0],y_min_max[1]) # cut y-axis off at zero   
  ax2[0].set_xlim(x_min_max[0],x_min_max[1])
  xtklbls = ["" for ix in range(0,len(x)+1,10)]
  ax2[0].set_xticks(x[range(0,len(x)+1,10)], xtklbls)   
  # set the line widths of the axes
  for axis in ['top','bottom','left','right']:
     ax2[0].spines[axis].set_linewidth(1.5)     
  ax2[0].tick_params(direction='inout', length=8, width=lw) # set inside facing ticks, ticklength, and tick line width
  ax2[0].tick_params(axis='both', labelsize=fs, rotation=0)  
  ax2[0].tick_params(axis='both',which="minor",direction='inout', length=8, width=1.5) # set inside facing ticks, ticklength, and tick line width
  for label in ax2[0].get_xticklabels():
     label.set_horizontalalignment('center')
  at = AnchoredText(FIGLBLS[0], prop=dict(size=fs), frameon=False, loc='upper right')
  ax2[0].add_artist(at) 

  Y100 = np.multiply(stats_sd[2,:],(np.pi/6)*dpg**3)
  Y0 = np.multiply(stats_sd[0,:],(np.pi/6)*dpg**3)
  Ymean = np.multiply(stats_sd[3,:],(np.pi/6)*dpg**3)
  y_min_max = np.array([10**(-3),10**4])  
  #y_min_max = np.array([np.nanmin(Y0[Y0>0]),np.nanmax(Y100[Y100>0])])
  #ax2[1].plot(x,Y100,'--r',lw=2)
  #ax2[1].plot(x,Ymean,'-k',lw=2) 
  #ax2[1].plot(x,Y0,'--r',lw=2)
  ax2[1].fill_between(x, Y100, Ymean, color='green',alpha=0.5) 
  ax2[1].fill_between(x, Ymean, Y0, color='green',alpha=0.5)     
  ax2[1].set_ylabel(r"$\dfrac{{\rm d}V}{{\rm d} \log D} \ (\rm nm^3 \ cm^{-3})$") #,,fontsize=40font='serif',fontname="Times New Roman"
  ax2[1].set_xlabel(r"Dry $D$ (nm)") 
  ax2[1].set_xscale("log")
  ax2[1].set_yscale("log")      
  ax2[1].set_ylim(y_min_max[0],y_min_max[1]) # cut y-axis off at zero   
  ax2[1].set_xlim(x_min_max[0],x_min_max[1])
  xtklbls = ["%i"%(x[ix]) for ix in range(0,len(x)+1,10)]
  ax2[1].set_xticks(x[range(0,len(x)+1,10)], xtklbls)   
  # set the line widths of the axes
  for axis in ['top','bottom','left','right']:
     ax2[1].spines[axis].set_linewidth(1.5)     
  ax2[1].tick_params(direction='inout', length=8, width=lw) # set inside facing ticks, ticklength, and tick line width
  ax2[1].tick_params(axis='both', labelsize=fs, rotation=0)  
  ax2[1].tick_params(axis='both',which="minor",direction='inout', length=8, width=1.5) # set inside facing ticks, ticklength, and tick line width
  for label in ax2[1].get_xticklabels():
     label.set_horizontalalignment('center')
  at = AnchoredText(FIGLBLS[1], prop=dict(size=fs), frameon=False, loc='upper left')
  ax2[1].add_artist(at)     

  #display and save figure using the *.ict data filename 
  plt.subplots_adjust(left=0.21, bottom=0.10, right=0.95, top=0.95)
  plt.savefig(synthetic_retrieval_dir / f"Synthetic_{instrument_label}_dry", dpi=300)
  plt.close() # #
  cols = ["Dp","0","10","25","50","75","90","100","mean","stdev","count"]
  colnames = ','.join(e for e in cols)
  rows = ["%i"%(x[ix]) for ix in range(0,len(x))]
  str_data = np.char.mod("%10.6f", stats_sd.T)
  str_data= np.column_stack((rows,str_data))
  output_filename = synthetic_retrieval_dir / f"Synthetic_DataRetrievals_{instrument_label}_SD_stats.csv"
  with open(output_filename, 'w') as f:
     np.savetxt(f, str_data, delimiter=', ', fmt='%s', header=colnames)  #  

  rcParams['figure.figsize'] = 6, 7.5
  FIGLBLS = ["(a)","(b)","(c)"]
  bounds = bds4#[rsindex,:]
  lenbnds = len(bounds)
  boundsLbs = bounds.astype(str)
  boundsLbs[lenbnds-2] = f">{boundsLbs[lenbnds-2]}"
  boundsLbs[lenbnds-1] = ""
  norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
  fig,ax2=plt.subplots(3, 1) # create figure and subplot
  y = sd1.T
  y_min_max = np.array([0.01,10**7])  
  ybins = np.logspace(-1,7, num=64, endpoint=True, base=10.0)
  xbins = dpg*1000
  x = np.ones((len(y[:,0]),1))*xbins
  x = np.squeeze(x.reshape(-1,1))
  x_min_max = np.array([D_grd["dpg"][0],D_grd["dpg"][-1]])
  y = np.squeeze(y.reshape(1,-1))
  Y100 = stats_sd[2,:]
  Y0 = stats_sd[0,:]
  Ymean = stats_sd[3,:]
  Y10_measured = sdfm[:,2]
  Y90_measured = sdfm[:,6]
  #y = list(itertools.chain(*y))
  #x = list(itertools.chain(*x))
  H, xedges, yedges = np.histogram2d(x,y,bins=([xbins, ybins]),range=([x_min_max, y_min_max]))#
  H = H.T
  X, Y = np.meshgrid(xedges, yedges)#
  im = ax2[0].pcolormesh(X,Y,H, cmap=cmap, norm=norm)
  ax2[0].set_facecolor(gry) 
  #y_min_max = np.array([np.nanmin(Y10[Y10>0]),np.nanmax(Y10[Y10>0])])
  #ax2[0].plot(xbins,Y100,'--',color='xkcd:fuchsia',lw=2)
  #ax2[0].plot(xbins,Ymean,'-',color='xkcd:fuchsia',lw=2) 
  #ax2[0].plot(xbins,Y0,'--',color='xkcd:fuchsia',lw=2)
  ax2[0].plot(xbins,Y10_measured,'--',color='xkcd:fuchsia',lw=2)#,'.',color='xkcd:red',lw=2)#
  ax2[0].plot(xbins,Y90_measured,'--',color='xkcd:fuchsia',lw=2)#,'.',color='xkcd:red',lw=2)#
  #ax2[0].fill_between(xbins, Y100, Ymean, color='green',alpha=0.5) 
  #ax2[0].fill_between(xbins, Ymean, Y0, color='green',alpha=0.5)     
  ax2[0].set_ylabel(r"$\dfrac{{\rm d}N}{{\rm d} \log D} \ (\rm cm^{-3})$") #,,fontsize=40font='serif',fontname="Times New Roman"
  #ax2[0].set_xlabel(r"Dry $D$ (nm)") 
  ax2[0].set_xscale("log")
  ax2[0].set_yscale("log")      
  ax2[0].set_ylim(y_min_max[0],y_min_max[1]) # cut y-axis off at zero   
  ax2[0].set_xlim(x_min_max[0],x_min_max[1])
  xtklbls = ["" for ix in range(0,len(D_grd["lbls"]))]
  ax2[0].set_xticks(D_grd["lbls"], xtklbls)  
  # set the line widths of the axes
  for axis in ['top','bottom','left','right']:
    ax2[0].spines[axis].set_linewidth(1.5)     
  ax2[0].tick_params(direction='inout', length=8, width=lw) # set inside facing ticks, ticklength, and tick line width
  ax2[0].tick_params(axis='both', labelsize=fs, rotation=0)  
  ax2[0].tick_params(axis='both',which="minor",direction='inout', length=8, width=1.5) # set inside facing ticks, ticklength, and tick line width
  for label in ax2[0].get_xticklabels():
    label.set_horizontalalignment('center')
  at = AnchoredText(FIGLBLS[0], prop=dict(size=fs), frameon=False, loc='upper left')
  ax2[0].add_artist(at)
  y = np.multiply(sd1.T,(np.pi)*(dpg**2))
  y = np.squeeze(y.reshape(-1,1))
  Y100 = np.multiply(stats_sd[2,:],(np.pi)*(dpg)**2)
  Y0 = np.multiply(stats_sd[0,:],(np.pi)*(dpg)**2)
  Ymean = np.multiply(stats_sd[3,:],(np.pi)*(dpg)**2)
  Y10_measured = np.multiply(sdfm[:,2],(np.pi)*(dpg)**2)
  Y90_measured = np.multiply(sdfm[:,6],(np.pi)*(dpg)**2)
  y_min_max = np.array([np.nanmin(Y0),np.nanmax(Y100)])  
  y_min_max = np.array([10**(-5),10**4])  
  ybins = np.logspace(-8,4, num=64, endpoint=True, base=10.0)
  H, xedges, yedges = np.histogram2d(x,y,bins=([xbins, ybins]),range=([x_min_max, y_min_max]))#
  H = H.T
  X, Y = np.meshgrid(xedges, yedges)#
  im = ax2[1].pcolormesh(X,Y,H, cmap=cmap, norm=norm)
  ax2[1].set_facecolor(gry) 
  #y_min_max = np.array([np.nanmin(Y0[Y0>0]),np.nanmax(Y100[Y100>0])])
  #ax2[1].plot(xbins,Y100,'--',color='xkcd:fuchsia',lw=2)
  #ax2[1].plot(xbins,Ymean,'-',color='xkcd:fuchsia',lw=2) 
  #ax2[1].plot(xbins,Y0,'--',color='xkcd:fuchsia',lw=2)
  ax2[1].plot(xbins,Y10_measured,'--',color='xkcd:fuchsia',lw=2)#,'.',color='xkcd:red',lw=2)#
  ax2[1].plot(xbins,Y90_measured,'--',color='xkcd:fuchsia',lw=2)#,'.',color='xkcd:red',lw=2)#
  #ax2[1].fill_between(xbins, Y100, Ymean, color='green',alpha=0.5) 
  #ax2[1].fill_between(xbins, Ymean, Y0, color='green',alpha=0.5)     
  ax2[1].set_ylabel(r"$\dfrac{{\rm d}S}{{\rm d} \log D} \ (\rm nm^3 \ cm^{-3})$") #,,fontsize=40font='serif',fontname="Times New Roman"
  ax2[1].set_xscale("log")
  ax2[1].set_yscale("log")      
  ax2[1].set_ylim(y_min_max[0],y_min_max[1]) # cut y-axis off at zero   
  ax2[1].set_xlim(x_min_max[0],x_min_max[1])
  xtklbls = ["" for ix in range(0,len(D_grd["lbls"]))]
  ax2[1].set_xticks(D_grd["lbls"], xtklbls)  
  # set the line widths of the axes
  for axis in ['top','bottom','left','right']:
    ax2[1].spines[axis].set_linewidth(1.5)     
  ax2[1].tick_params(direction='inout', length=8, width=lw) # set inside facing ticks, ticklength, and tick line width
  ax2[1].tick_params(axis='both', labelsize=fs, rotation=0)  
  ax2[1].tick_params(axis='both', which="minor", direction='inout', length=8, width=1.5) # set inside facing ticks, ticklength, and tick line width
  for label in ax2[1].get_xticklabels():
    label.set_horizontalalignment('center')
  at = AnchoredText(FIGLBLS[1], prop=dict(size=fs), frameon=False, loc='upper left')
  ax2[1].add_artist(at)   

  y = np.multiply(sd1.T,(np.pi/6)*(dpg**3))
  y = np.squeeze(y.reshape(-1,1))
  Y100 = np.multiply(stats_sd[2,:],(np.pi/6)*(dpg)**3)
  Y0 = np.multiply(stats_sd[0,:],(np.pi/6)*(dpg)**3)
  Ymean = np.multiply(stats_sd[3,:],(np.pi/6)*(dpg)**3)
  Y10_measured = np.multiply(sdfm[:,2],(np.pi/6)*(dpg)**3)
  Y90_measured = np.multiply(sdfm[:,6],(np.pi/6)*(dpg)**3)
  #y_min_max = np.array([np.nanmin(Y0),np.nanmax(Y100)])  
  y_min_max = np.array([10**(-8),10**3])  
  ybins = np.logspace(-8,4, num=64, endpoint=True, base=10.0)
  H, xedges, yedges = np.histogram2d(x,y,bins=([xbins, ybins]),range=([x_min_max, y_min_max]))#
  H = H.T
  X, Y = np.meshgrid(xedges, yedges)#
  im = ax2[2].pcolormesh(X,Y,H, cmap=cmap, norm=norm)
  ax2[2].set_facecolor(gry) 
  #y_min_max = np.array([np.nanmin(Y0[Y0>0]),np.nanmax(Y100[Y100>0])])
  #ax2[2].plot(xbins,Y100,'--',color='xkcd:fuchsia',lw=2)
  #ax2[2].plot(xbins,Ymean,'-',color='xkcd:fuchsia',lw=2) 
  #ax2[2].plot(xbins,Y0,'--',color='xkcd:fuchsia',lw=2)#
  ax2[2].plot(xbins,Y10_measured,'--',color='xkcd:fuchsia',lw=2)#,'.',color='xkcd:red',lw=2)#
  ax2[2].plot(xbins,Y90_measured,'--',color='xkcd:fuchsia',lw=2)#,'.',color='xkcd:red',lw=2)#
  #ax2[2].fill_between(xbins, Y100, Ymean, color='green',alpha=0.5) 
  #ax2[2].fill_between(xbins, Ymean, Y0, color='green',alpha=0.5)     
  ax2[2].set_ylabel(r"$\dfrac{{\rm d}V}{{\rm d} \log D} \ (\rm nm^3 \ cm^{-3})$") #,,fontsize=40font='serif',fontname="Times New Roman"
  ax2[2].set_xlabel(r"Dry $D$ (nm)") 
  ax2[2].set_xscale("log")
  ax2[2].set_yscale("log")      
  ax2[2].set_ylim(y_min_max[0],y_min_max[1]) # cut y-axis off at zero   
  ax2[2].set_xlim(x_min_max[0],x_min_max[1])
  xtklbls = [r"10$^{%i}$"%np.log10(D_grd["lbls"][ix]) for ix in range(0,len(D_grd["lbls"]))]
  ax2[2].set_xticks(D_grd["lbls"],xtklbls)
  # set the line widths of the axes
  for axis in ['top','bottom','left','right']:
    ax2[2].spines[axis].set_linewidth(1.5)     
  ax2[2].tick_params(direction='inout', length=8, width=lw) # set inside facing ticks, ticklength, and tick line width
  ax2[2].tick_params(axis='both', labelsize=fs, rotation=0)  
  ax2[2].tick_params(axis='both', which="minor", direction='inout', length=8, width=1.5) # set inside facing ticks, ticklength, and tick line width
  for label in ax2[2].get_xticklabels():
    label.set_horizontalalignment('center')
  at = AnchoredText(FIGLBLS[2], prop=dict(size=fs), frameon=False, loc='upper left')
  ax2[2].add_artist(at)     

  cax = plt.axes([0.775, 0.1, 0.055, 0.85])
  cbar =  plt.colorbar(im,cax=cax,cmap=cmap, norm=norm,boundaries=bounds,ticks=bounds,format='%1i')
  cbar.set_ticklabels(boundsLbs) 
  cbar.outline.set_linewidth(1.5)
  cbar.ax.tick_params(length=8, width=lw, which="major")
  cbar.set_label('count',labelpad=-10)
  #display and save figure using the *.ict data filename 
  plt.subplots_adjust(left=0.18, bottom=0.11, right=0.75, top=0.95)
  plt.savefig(synthetic_retrieval_dir / "Synthetic_DataRetrievals_heatmapplot_dry", dpi=300)
  plt.close() #   
  

  rcParams['figure.figsize'] = 6, 9.5
  fig,ax2=plt.subplots(4, 1) # create figure and subplot
  #fig,ax2=plt.subplots(1, 1) # create figure and subplot
  FIGLBLS = ["(a)","(b)","(c)","(d)"]
  ttl = ["RRI","IRI",r"$\kappa$",r"$f$(RH)"]  #
  yMin = np.array([1.5,0,0,1])
  yMax = np.array([1.6,0.08, 1.4, 4])
  for i2 in range(len(y2[:,0])):
   y = y2[i2,:]  #
   print(np.std(y[np.where(np.logical_not(np.isnan(y)))[0]])," ",ttl[i2])
   ax2[i2].set_yscale("log")   
   ax2[i2].hist(y,bins=Bin[Lst[i2]]) 
   ax2[i2].set_xlabel(f'{ttl[i2]}', fontsize=fs) # set xaxis label 
   ax2[i2].set_ylabel("count", fontsize=fs) # set yaxis label      
   ax2[i2].set_xlim(yMin[i2],yMax[i2])    
   # set the line widths of the axes
   for axis in ['top','bottom','left','right']:
       ax2[i2].spines[axis].set_linewidth(1.5)     
   ax2[i2].tick_params(direction='inout', length=8, width=lw) # set inside facing ticks, ticklength, and tick line width
   ax2[i2].tick_params(axis='both', labelsize=fs, rotation=0)  
   ax2[i2].tick_params(axis='y',which="minor",direction='inout', length=8, width=1.5) # set inside facing ticks, ticklength, and tick line width  #
   for label in ax2[i2].get_xticklabels():
       label.set_horizontalalignment('center')
   #display and save figure using the *.ict data filename 
   at = AnchoredText(FIGLBLS[i2], prop=dict(size=fs), frameon=False, loc='upper right')
   ax2[i2].add_artist(at)
  plt.subplots_adjust(bottom=0.1, right=0.75, top=0.9)  #
  plt.tight_layout()
  plt.savefig(synthetic_retrieval_dir / "Synthetic_DataRetrievals_histograms", dpi=300)
  plt.close() ##
  cols = ["param","0","50","68","95","100","mn","xstdev","confint-","confint+","npt"]
  colnames = ','.join(e for e in cols)  
  rows = Lst
  str_data = np.char.mod("%10.6f", stats_y2.T)
  str_data= np.column_stack((rows,str_data))
  output_filename = synthetic_retrieval_dir / "Synthetic_DataRetrievals_Kappa_CRI_stats.csv"
  with open(output_filename, 'w') as f:
       np.savetxt(f, str_data, delimiter=', ', fmt='%s', header=colnames)  
