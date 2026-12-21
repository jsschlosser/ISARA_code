from netCDF4 import Dataset    # Note: python is case-sensitive!
import numpy as np

def cf19(data_path, data, Dims, GlobParams):
    """Writes a netCDF data file that is CF1.9 compliant.
    
    This function creates a new netCDF file, sets up its dimensions, 
    applies global configuration metadata, and populates the file with 
    compressed variables and their associated variable-level attributes.

    :Authors: Joseph Schlosser
    :Revised: 4 Aug 2026
    :Language Revision: Python 3.12.13 (Ubuntu 26.04 LTS)

    Requirements
    ------------ 
    * ``numpy``
    * ``netCDF4``

    :param data_path: The filesystem path where the netCDF file should be created.
    :type data_path: str
    :param data: A nested dictionary containing data arrays, variable grouping maps, 
                 dimension associations, and variable-level attributes.
                 
                 Must contain the following keys:
                 
                 * **SourceFlag**: (dict) Maps variable keys to their group directory string.
                 * **Dims**: (dict) Maps variable keys to a tuple/list of dimension names.
                 * **VariableAttributes**: (dict) Nested dictionary mapping variable keys to another dictionary of attribute name-value pairs.
                 * **[variable_keys]**: (numpy.ndarray) The actual data arrays to be written.
    :type data: dict
    :param Dims: A dictionary mapping dimension names to their integer lengths.
                 Example: ``{"time": 24, "lat": 180, "lon": 360}``
    :type Dims: dict
    :param GlobParams: Global metadata attributes to apply directly to the netCDF dataset root.
                       Must include a ``'format'`` key specifying the netCDF variant 
                       (e.g., ``'NETCDF4'``, ``'NETCDF4_CLASSIC'``).
    :type GlobParams: dict

    .. note::
       * Floating-point data (``float64``) is downcasted to single-precision (``f4``)
         unless the key is overridden in the optional ``VariableDtypes`` dictionary.
       * 64-bit integer data (``int64``) is downcasted to standard integer (``i4``).
       * Deflate compression (``zlib=True``) is enabled by default at level 4.
       * Variable attributes defined as ``'unitless'`` are automatically replaced with ``'1'`` to adhere to CF conventions.
    """
    #Opening a file, creating a new Dataset 

    with Dataset(data_path, mode='w', format=GlobParams['format']) as ncfile:
        for dim_key in Dims:
            ncfile.createDimension(dim_key, Dims[dim_key])
        ncfile.setncatts(GlobParams)
        for key, values in data.items():
            if isinstance(values, dict):
                if 'GlobalAttributes' in values:
                    ncfile.setncatts(values['GlobalAttributes'])
                continue
            if isinstance(values, str) or key.startswith(("dndlogdp_bin", "dp")):
                continue
            key_parts = key.split('_')
            var_name = '_'.join(key_parts[:-1]) if len(key_parts) > 1 else key
            var_dir = data['SourceFlag'][key]
            var_dirname = f'{var_dir}/{var_name}' if var_dir else var_name
            shap_keys = data['Dims'][key] if var_dir else data['Dims'].get(key, var_name)
            dtype = 'f4' if values.dtype == 'float64' else (
                'i4' if values.dtype == 'int64' else values.dtype
            )
            dtype = data.get('VariableDtypes', {}).get(key, dtype)
            a = ncfile.createVariable(var_dirname, dtype, shap_keys, zlib=True, complevel=4)
            for name, value in data['VariableAttributes'][key].items():
                if isinstance(value, str) and value == 'unitless':
                    value = '1'
                a.UnusedNameAttribute = value
                a.renameAttribute("UnusedNameAttribute", name)
            a[...] = values

if __name__ == "__main__":
    # 1. Setup sample system dimensions
    mock_dims = {
        "time": 5,
        "lat": 4,
        "lon": 3
    }

    # 2. Setup structural file layout parameters
    mock_glob_params = {
        "format": "NETCDF4",
        "title": "Aerosol Measurement Campaign Data",
        "conventions": "CF-1.9",
        "history": "Created for functional integration testing."
    }

    # 3. Setup core variables and required metadata mapping hierarchies
    mock_data = {
        # Internal configuration elements tracking group targets
        "SourceFlag": {
            "temperature_kelvin": "met_vars",
            "relative_humidity": ""  # Written to root directory directly
        },
        # Internal mapping identifying dimension bounds
        "Dims": {
            "temperature_kelvin": ("time", "lat", "lon"),
            "relative_humidity": ("time",)
        },
        # Attribute configuration profiles
        "VariableAttributes": {
            "temperature_kelvin": {
                "long_name": "Ambient Air Temperature",
                "units": "K"
            },
            "relative_humidity": {
                "long_name": "Relative Humidity",
                "units": "unitless"  # Will automatically translate to "1"
            }
        },
        # Dummy matrix values matching specified shapes
        "temperature_kelvin": np.random.uniform(270.0, 310.0, size=(5, 4, 3)).astype('float64'),
        "relative_humidity": np.random.uniform(10.0, 95.0, size=(5,)).astype('float64')
    }

    # Run the execution wrapper
    print("Initializing netCDF Generation Routine...\n")
    cf19(data_path="test_output.nc", data=mock_data, Dims=mock_dims, GlobParams=mock_glob_params)
