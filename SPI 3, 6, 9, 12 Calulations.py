#!/usr/bin/env python
# coding: utf-8

# # Standardized Precipitation Index (SPI) - Multi Timescale

# In[5]:


import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as st
import rioxarray
import os
import warnings
from warnings import filterwarnings


# In[6]:


# Step 1: Set Working Directory
os.chdir(r"D:\PAU document\Thesis\Analysis\Raster Datas\Variables\Lake_Tana SPI\Row data")
print(os.getcwd())


# In[20]:


# Step 2: Load Precipitation Data (Monthly Totals)

ds = xr.open_dataset(r"D:\PAU document\Thesis\Analysis\Row Data\lake_tana_monthly_climatology_1983_2012.nc")
pr = ds['pr']   # Change variable name if needed
pr = pr.sortby("time")

# Restrict dataset to study period
pr = pr.sel(time=slice("2000-01-01", "2000-12-01"))
print("Precipitation data loaded:",pr)


# In[21]:


print(pr)
print("Number of time steps:", pr.sizes["time"])


# In[22]:


# Step 3: SPI Function
def spi(ds, thresh, dimension="time"):
    """
    Compute Standardized Precipitation Index (SPI) at given time scale.
    ds        : xarray.DataArray (monthly precipitation)
    thresh    : time scale (e.g. 12 for SPI-12)
    dimension : name of time dimension
    """
    # Rolling mean
    ds_ma = ds.rolling(time=thresh, center=False).mean()

    # Log transform (avoid inf)
    ds_ln = np.log(ds_ma)
    ds_ln = ds_ln.where(~np.isinf(ds_ln))

    # Mean and sum of logs
    ds_mu = ds_ma.mean(dimension)
    ds_sum = ds_ln.sum(dimension)

    # Gamma distribution parameters
    n = ds_ln[thresh-1:, :, :].count(dimension)
    A = np.log(ds_mu) - (ds_sum / n)
    alpha = (1 / (4 * A)) * (1 + np.sqrt(1 + (4 * A) / 3))
    beta = ds_mu / alpha

    # Gamma CDF
    gamma_func = lambda data, a, scale: st.gamma.cdf(data, a=a, scale=scale)
    gamma_cdf = xr.apply_ufunc(gamma_func, ds_ma, alpha, beta)

    # SPI = inverse normal of CDF
    norm_spi = xr.apply_ufunc(lambda data: st.norm.ppf(data, loc=0, scale=1), gamma_cdf)

    return norm_spi


# In[23]:


# Step 4: Helper Function to Process SPI Scales

def calculate_spi_scale(pr_data, scale):
    print(f"Computing SPI-{scale}...")
    spi_data = spi(pr_data, thresh=scale, dimension="time")
    spi_ann = spi_data.groupby("time.year").mean("time")
    spi_ann = spi_ann.rename({"year": "time"})
    if "latitude" in spi_ann.dims:
        spi_ann = spi_ann.rename({"latitude": "lat", "longitude": "lon"})
    spi_ann.rio.write_crs("EPSG:4326", inplace=True)
    return spi_ann


# In[26]:


# Step 5: Compute SPI at Multiple Scales

spi_3_ann  = calculate_spi_scale(pr, 3)
spi_6_ann  = calculate_spi_scale(pr, 6)
spi_9_ann  = calculate_spi_scale(pr, 9)
spi_12_ann = calculate_spi_scale(pr, 12)
#spi_24_ann = calculate_spi_scale(pr, 24)


# In[27]:


# Step 6: Export Each SPI to NetCDF
spi_3_ann.to_netcdf("SPI3_ENACT_Annual_1983_2012.nc")
spi_6_ann.to_netcdf("SPI6_ENACT_Annual_1983_2012.nc")
spi_9_ann.to_netcdf("SPI9_ENACT_Annual_1983_2012.nc")
spi_12_ann.to_netcdf("SPI12_ENACT_Annual_1983_2012.nc")
#spi_24_ann.to_netcdf("SPI24_ENACT_Annual_1983_2012.nc")

print("✅ Exported SPI3, SPI6, SPI12, SPI24 annual NetCDF files")


# In[30]:


# Step 7: Quick Visual Check (First Year)

for scale, data in zip([3, 6, 9, 12, 24], [spi_3_ann, spi_6_ann, spi_9_ann, spi_12_ann]): #spi_24_ann ]):
    plt.figure(figsize=(10,6))
    data.isel(time=0).plot(cmap="BrBG", vmin=-3, vmax=3)
    plt.title(f"Annual SPI-{scale} (First Year: {int(data.time.values[0])})")
    plt.show()


# In[31]:


# Step 8: Mean SPI Maps (1983–2012 Average)

spi3_mean  = spi_3_ann.mean(dim="time")
spi6_mean  = spi_6_ann.mean(dim="time")
spi9_mean  = spi_9_ann.mean(dim="time")
spi12_mean = spi_12_ann.mean(dim="time")
#spi24_mean = spi_24_ann.mean(dim="time")

spi3_mean.to_netcdf("SPI3_ENACT_Mean_1983_2012.nc")
spi6_mean.to_netcdf("SPI6_ENACT_Mean_1983_2012.nc")
spi9_mean.to_netcdf("SPI9_ENACT_Mean_1983_2012.nc")
spi12_mean.to_netcdf("SPI12_ENACT_Mean_1983_2012.nc")
#spi24_mean.to_netcdf("SPI24_ENACT_Mean_1983_2012.nc")

print("✅ Mean SPI maps (2071_2100) saved.")


# In[ ]:


# Step 6A: Export Each Yearly SPI as GeoTIFF Files
output_folder = r"D:\PAU document\Thesis\Analysis\Raster Datas\SPI_TIF_Annual"
os.makedirs(output_folder, exist_ok=True)

# Dictionary of SPI datasets
spi_dict = {
    "SPI3": spi_3_ann,
    "SPI6": spi_6_ann,
    "SPI9": spi_9_ann,
    "SPI12": spi_12_ann,
    "SPI24": spi_24_ann,
}

for spi_name, spi_data in spi_dict.items():
    print(f"Exporting yearly GeoTIFFs for {spi_name}...")
    for i, year in enumerate(spi_data.time.values):
        year_int = int(year)
        # Extract one year's data
        spi_year = spi_data.sel(time=year)
        # Output filename
        output_tif = os.path.join(output_folder, f"{spi_name}_{year_int}.tif")
        # Write CRS and export
        spi_year.rio.write_crs("EPSG:4326", inplace=True)
        spi_year.rio.to_raster(output_tif)
    print(f"✅ Finished exporting {spi_name} annual rasters.")


# In[1]:


# === 🆕 Step 9: Export Mean SPI Maps as GeoTIFF Rasters ===
def export_to_tiff(spi_data, scale):
    tiff_name = f"SPI{scale}_Mean_1983_2012.tif"
    spi_data.rio.to_raster(tiff_name)
    print(f"🗺️  Saved: {tiff_name}")

# Write GeoTIFFs
export_to_tiff(spi3_mean, 3)
export_to_tiff(spi6_mean, 6)
export_to_tiff(spi9_mean, 9)
export_to_tiff(spi12_mean, 12)
export_to_tiff(spi24_mean, 24)

print("✅ All mean SPI maps exported as GeoTIFFs for ArcMap visualization.")


# In[ ]:




