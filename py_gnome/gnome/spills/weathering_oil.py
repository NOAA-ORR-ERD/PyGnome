"""
Base class for a weathering oil

This can't do anything, but provided the API required to

implement an oil that can be used with the GNOME weathering algorithms

Current implementation in GnomeOil

Experimental implementation in TamocOil.

"""


import numpy as np

from gnome.array_types import gat
from gnome.persist import Float, Int, NumpyArraySchema, SchemaNode, String, drop

from .substance import Substance, SubstanceSchema


class WeatheringOilSchema(SubstanceSchema):
    """
    Schema for Gnome Oil
    """
    oil_name = SchemaNode(
        String(), missing=drop, save=True, update=True
    )
    '''schema for Oil object'''
    api = SchemaNode(
        Float(), missing=drop, save=True, update=True
    )
    pour_point = SchemaNode(
        Float(), missing=drop, save=True, update=True
    )
    bullwinkle_fraction = SchemaNode(
        Float(), missing=drop, save=True, update=True
    )
    original_bullwinkle_fraction = SchemaNode(
        Float(), missing=drop, save=True, update=True
    )
    bullwinkle_time = SchemaNode(
        Float(), missing=drop, save=True, update=True
    )
    original_bullwinkle_time = SchemaNode(
        Float(), missing=drop, save=True, update=True
    )
    emulsion_water_fraction_max = SchemaNode(
        Float(), missing=drop, save=True, update=True
    )
    original_emulsion_water_fraction_max = SchemaNode(
        Float(), missing=drop, save=True, update=True
    )
    densities = NumpyArraySchema(missing=drop, save=True, update=True)
    density_ref_temps = NumpyArraySchema(missing=drop, save=True, update=True)
    density_weathering = NumpyArraySchema(missing=drop, save=True, update=True)
    kvis = NumpyArraySchema(missing=drop, save=True, update=True)
    kvis_ref_temps = NumpyArraySchema(missing=drop, save=True, update=True)
    kvis_weathering = NumpyArraySchema(missing=drop, save=True, update=True)
    mass_fraction = NumpyArraySchema(missing=drop, save=True, update=True)
    boiling_point = NumpyArraySchema(missing=drop, save=True, update=True)
    molecular_weight = NumpyArraySchema(missing=drop, save=True, update=True)
    component_density = NumpyArraySchema(missing=drop, save=True, update=True)
    num_components = SchemaNode(Int(), missing=drop, save=True, update=True)

class WeatheringOil(Substance):
    """
    Class to create an oil for use in Gnome
    """
    is_weatherable = True

    # No __init__ -- that will be customized.

    def __hash__(self):
        """
        needs to be hashable, so that it can be used in lru-cache

        Oils will hash equal if they are the same object
        and have the same mass_fraction_array

        Maybe more should be included? but hopefully that's the only thing that changes on the model run.
        """
        return hash(id(self), self.mass_fraction.tobytes())

    def __deepcopy__(self, memo):
        """
        Implementation of a deep copy -- uses the GNOME serialization
        """
        return self.deserialize(self.serialize())

    def _set_up_array_types(self):
        # add the array types that this substance DIRECTLY initializes
        self.array_types.update(
            {'density': gat('density'), 'viscosity': gat('viscosity'), 'mass_components': gat('mass_components')}
        )
        self.array_types['mass_components'].shape = (self.num_components,)
        self.array_types['mass_components'].initial_value = (self.mass_fraction,)

    def _set_pc_values(self, prop, values):
        """
        utility that sets a property to each pseudo component

        checks that it's the right size, and converts to an array
        """
        if len(values) != self.num_components:
            raise ValueError(f"must be the same number of {prop} as there "
                             "are pseudo components")
        setattr(self, prop, np.array(values, dtype=np.float64))

    def initialize_elements(self, to_rel, arrs, environment=None):
        '''
        initializes the data arrays for  the elements
        from the substance

        ToDo: Document what needs to be initialized!

        :param to_rel - number of new LEs to initialize
        :param arrs - dict-like of data arrays representing LEs
                      e.g. spill container

        Draft of what should be done:

        set: ``fate_status``,  ``mass_components``

        * Maybe: viscosity, density

        '''
        # subclasses should call:
        # super().initialize_elements(to_rel, arrs)
        raise NotImplementedError

    def vapor_pressure(self, temp, atmos_pressure=101325.0):
        """
        the vapor pressure of the PCs at a given temperature
        water_temp and boiling point units are Kelvin

        :param temp: temperature in K
        :param atmos_pressure=101325.0: Atmospheric Pressure

        :returns: vapor_pressure array in SI units (Pascals)
        """
        raise NotImplementedError

    def density_at_temp(self, temperature=288.15):
        """
        Return the density for the substance at the given temperature.

        It should use the current properties (e.g. weathering state) to compute this.

        Fixme: should there be a default temp??

        :param temperature=288.15: temperature in K

        """
        raise NotImplementedError

    def kvis_at_temp(self, temp_k=288.15):
        """
        Compute the kinematic viscosity of the oil as a function of temperature

        :param temp_k: temperatures to compute at: can be scalar or
                       array of values.  Should be in Kelvin

        viscosity as a function of temp is given by:
        v = A exp(k_v2 / T)

        with constants determined from measured data

        This should compute the viscosity of oil in its current state -- e.g. weathered.
        """
        raise NotImplementedError
