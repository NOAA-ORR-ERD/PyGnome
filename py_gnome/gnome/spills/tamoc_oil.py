"""
tamoc_oil.py
------------

A module to define a `TamocOil` class that will define a `Substance` that can
be used in `PyGnome` to replace a `GnomeOil` object. This class uses the
equations of station from `tamoc` defined in the discrete bubble model `dbm`
module of `tamoc`.

NOTES:  It looks like a GnomeOil never considers the changing mass composition when reporting back its density.  Need to ask Chris where density per pseudo-component is implemented. 


"""
# S. Socolofsky, Texas A&M University, December 5, 2026, <socolofs@tamu.edu>

from functools import lru_cache

import numpy as np

from gnome.spills.weathering_oil import WeatheringOil

try:
    from tamoc import dbm
    from tamoc.utils import eos_utils
except ImportError:
    print("The tamoc package needs to be installed in order to use a TamocOil")
    raise


# ruff: noqa: B019  # using lru_cache on methods.

class TamocOil(WeatheringOil):
    """
    docstring for TamocOil
    
    Parameters
    ----------
    oil_name : str
        A string to use as the oil name
    fluid : `dbm.FluidMixture`
        A discrete bubble model `FluidMixture` object from `tamoc`.
    mass_frac : ndarray
        A `numpy` array of mass fractions for each component in the mixture
        composition, --.
    phase : int
        The thermodynamic phase in which to expect the fluid:  0 = gas, 
        1 = liquid, 2 = mixed-phase fluid.
    windage_params : dict
        A dictionary of additional `gnome` windage parameters that will 
        apply to all Lagrangian elements that contain this substance.  These
        are the `windage_range` and `Windage_persist`.  You may use the 
        function `get_windage_params` to create this dictionary
    weathering_params : dict
        A dictionary of additional `gnome` parameters that are not computed
        by `tamoc` but are needed for weathering to work.  These support the 
        weathering methods in `gnome` and include `bullwinkle_fraction`, 
        `bullwinkle_time`, and `emulsion_water_fraction_max`.  You may use
        the function `get_weathering_params` to create this dictionary.
    substance_params : dict
        A dictionary of additional `gnome` parameters that are needed to 
        construct a correct `Substance` object.  These include `windage_range`,
        `windage_persist`
    
    """
    def __init__(self, oil_name, fluid, mass_frac, phase, 
        windage_params, weathering_params, **kwargs):
        
        # Store input args unique to tamoc
        self.dbm_mixture = fluid
        self.fp_type = phase

        # Store input args that should match the naming conventions in gnome
        self.oil_name = oil_name
        self.mass_fraction = mass_frac

        # Compute some derived attributes
        self.num_components = len(self.mass_fraction)
        
        # Store the weathering parameters (bullwinkles and emulsion mass
        # fractions)
        for param in weathering_params:
            setattr(self, param, weathering_params[param])
        
        # Get the standard density for this substance
        standard_density = self._get_standard_density()
        
        # Call the constructor...send the windages, standard density, and 
        # all other `kwargs` supplied by the user  
        super().__init__(
            windage_range=windage_params['windage_range'],
            windage_persist=windage_params['windage_persist'],
            standard_density=standard_density,
            **kwargs)

        # Set up the array types for populating the spill container
        #self._set_up_array_types()
    
    @classmethod
    def from_tamoc(cls, oil_name, composition, mass_frac, phase=1, 
        windage_params=None, weathering_params=None, **kwargs):
        """
        Create a `dbm.FluidMixture` from a list of `tamoc` componenents
        
        Parameters
        ----------
        oil_name : str
            A string to use as the oil name
        composition : list
            A list of string names defining the composition of the substance.
            The string names should match those distributed in the
            `ChemData.csv` file distributed with `tamoc`.
        mass_frac : ndarray
            A `numpy` array of mass fractions for each component in the 
        `   mixture composition, --.
        phase : int
            The thermodynamic phase in which to expect the fluid:  0 = gas, 
            1 = liquid, 2 = mixed-phase (gas or liquid depending on PT 
            conditions).
        gnome_params : dict
            A dictionary of additional `PyGnome` parameters that are not
            computed by `tamoc`
        
        """
        # Get default windage parameters if not provided
        if windage_params is None:
            windage_params = get_windage_params()

        # Get default weathering parameters if not provided
        if weathering_params is None:
            weathering_params = get_weathering_params()
                    
        # Create a FluidMixture object using the dbm module of tamoc
        fluid = dbm.FluidMixture(composition)
        
        # Make sure the mass fractions exactly add up to one
        mass_frac = mass_frac / np.sum(mass_frac)
        
        # Initialize this substance with this EOS model
        oil = cls.__new__(cls)
        oil.__init__(oil_name, fluid, mass_frac, phase, windage_params, 
            weathering_params, **kwargs)
        
        # Return the created object
        return oil
    
    def _get_standard_density(self):
        """
        Internal method to compute the substance density at PETE STP
        
        This method gets the standard temperature and pressure for petroleum
        engineering from `tamoc` and performs a flash calculation for this
        substance to get the composition of the gas and liquid phases at 
        standard conditions.  It is assumed that the standard density should
        be for the liquid.  This method first checks to make sure that at 
        least five percent of the mass is liquid, and if it is, computes the
        density of that liquid.  If instead less than five percent of the mass
        is liquid, the standard density is computed for the gas phase.
        
        This is an internal method that is not expected to be used by the
        user.  It relies on parameters stored in the object attributes 
        and the EOS in `tamoc` to perform these functions.  
    
        """
        # Get standard conditions for petroleum engineering
        T_std, P_std = eos_utils.pete_stp()
        
        # Perform a flash calculation to get the fluid compositions at this
        # condition
        m, xi, k = self.dbm_mixture.equilibrium(self.mass_fraction, T_std,
            P_std)
        
        # Standard density is used to convert between mass and barrels of 
        # oil; hence, it is expected to apply to the liquid phase
        if np.sum(m[1, :]) > 0.05:
            # There is a reasonable amount of liquid at this state
            mi = m[1,:]
            std_type = 1
        else:
            # This is actually almost all gas
            mi = m[0,:]
            std_type = 0
        
        # Compute the density this this phase
        return self.dbm_mixture.density(mi, T_std, P_std)[std_type,0]
    
    @lru_cache(2)
    def vapor_pressure(self, T, P_atm=101325.):
        """
        Return the vapor pressure at given conditions
        
        """
        return (0)
    
    @lru_cache(2)
    def density_at_temp(self, T=273.15+15.):
        """
        Return the fluid density at given temperature
        
        """
        return (0)
    
    @lru_cache(2)
    def kvis_at_temp(self, T=273.15+15., weathering=0.):
        """
        Return the kinematic viscosity at given temperature and weathering
        
        """
        return (0)
    
    def get(self, prop):
        """
        Get a property of the oil mixture
        
        """
        # May need a list of possible things that will be asked for.  For
        # example, I have the molecular weight stored in the dbm_mixture 
        # object, but I probably am not using the same name.  In these 
        # cases, I like to build a tranlation dictionary to apply to the
        # inputs to convert `gnome` properties to `tamoc` names.
        return (0)
    
    
    
        
def get_weathering_params(bullwinkle_fraction=0.3, bullwinkle_time=900,
        emulsion_water_fraction_max=0.6):
    """
    Function to set values for weathering parameters not computed by `tamoc`
    
    Some of the parameter values required by the weathering methods in
    `PyGnome` are not computed by `tamoc`.  If using a `tamoc` oil, these
    values need to be supplemented to the model.
    
    Parameters
    ----------
    bullwinkle_fraction : float
        The value of the bullwinkel fraction
    bullwinkle_time : int
        The time to reach the bullwinkle fraction, s
    emlsion_water_fraction_max : float
        Maximum water fraction expected within water-in-oil emulsions, --
    
    """
    # Create a keyword dictionary of parameters
    gnome_params = {}
    gnome_params['bullwinkle_fraction'] = bullwinkle_fraction
    gnome_params['original_bullwinkle_fraction'] = bullwinkle_fraction
    gnome_params['bullwinkle_time'] = bullwinkle_time
    gnome_params['original_bullwinkle_time'] = bullwinkle_time
    gnome_params['emulsion_water_fraction_max'] = \
            emulsion_water_fraction_max
    gnome_params['original_emulsion_water_fraction_max'] = \
        emulsion_water_fraction_max 
                       
    # Return the list of parameters
    return gnome_params

def get_windage_params(windage_range=(0.03, 0.03), windage_persist=900):
    """
    Values to use for the windage of floating particles of this `Substance`
    
    Parameters
    ----------
    windage_range : tuple, default=(0.03, 0.03)
        Range of windages for the `Substance` leeway. Each Lagrangian element
        that contains this substance definition will have windages chosen
        randomly from a uniform distribution between the values given. Windage
        is automatically reset after the `windage_persist` interval.
    windage_persist : int, default=900
        The persistence of windage values in seconds.  -1 or Inf means 
        infinite.
    
    """
    substance_params = {}
    substance_params['windage_range'] = windage_range
    substance_params['windage_persist'] = windage_persist
    
    return substance_params


         
