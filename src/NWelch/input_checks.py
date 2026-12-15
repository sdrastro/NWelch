# Check for appropriate inputs to various functions - if the
#    check is repeated in multiple functions, put it here to
#    clean up the quantitative code

import numpy as np


# Check that a keyword is a string
def check_string(keyword):
    return isinstance(keyword, str)


# Check for gradient-free red noise model fitting method
def minimize_method_check(minimize_method, quiet=False):
    if not check_string(minimize_method):
        if not quiet:
            print('minimize_method must be a string.')
            print('Defaulting to Nelder-Mead.')
        minimize_method = 'Nelder-Mead'
    else:
        if not ((minimize_method == 'Nelder-Mead') or \
             (minimize_method == 'TNC') or (minimize_method == 'Powell')):
            if not quiet:
                print('Choose gradient-free method: Nelder-Mead, TNC, or Powell.')
                print('Defaulting to Nelder-Mead.')
            minimize_method = 'Nelder-Mead'
    return minimize_method


def array_check(arr1, arr2, domain='time'):
    """check that two ndarrays have the same length.
    
    Args:
        arr1 (ndarray): first input array, either observation times or frequency grid.
        arr2 (ndarray): second input array - data, errors, or power spectrum estimate.

    Kwargs:
        domain (str): choose time or frequency.

    Returns:
        bool.

    Raises:
        ValueError.
    """
    valid_domain = (domain == 'time') or (domain == 'frequency')
    if not valid_domain:
        print("Domain choices are 'time' or 'frequency'. Defaulting to time.")
        domain = 'time'
    if domain == 'time':
        message = 'Need equal numbers of time stamps, data points and error bars.'
    else:
        message = 'Frequency grid and power spectrum estimate must have equal length.'
    try:
        test = (len(arr1) == len(arr2))
        if (not test):
            raise ValueError
    except ValueError:
        print(message)
        print("No object created")
        return False
    return True


# Check for valid window type: Must be 'KaiserBessel',
#   BlackmanHarris', or 'None'
def window_check(window):
    try:
        valid_window = ((window == 'BlackmanHarris') or \
                        (window == 'KaiserBessel') or (window == 'None'))
        if not valid_window:
            raise ValueError
    except ValueError:
        print("Invalid window type. Choose 'BlackmanHarris',") 
        print("'KaiserBessel', or 'None'. Defaulting to 'None'.")  
        window = 'None'
    return window


# Check for valid trend type: Must be 'linear' or 'quadratic'.
def trend_check(trend_type):
    valid_trend_type = ((trend_type == 'linear') or \
                        (trend_type == 'quadratic'))
    if not valid_trend_type:
         print("trend_type not understood. Options: 'linear' or 'quadratic'.")
         print('Defaulting to linear trend')
         trend_type = 'linear'
    return trend_type


# Check for Boolean keyword
def check_Bool(keyword, default): 
    if not isinstance(keyword, bool):
        keyword = default
    return keyword


# Check for valid number of bootstrap iterations
def check_bootstrap(Nboot, quiet=True):
    valid_N_bootstrap = isinstance(Nboot, int) and (Nboot >= 100)
    if not valid_N_bootstrap:
        if not quiet:
            print("Bootstrap off. To turn on, set integer >= 100")
        Nboot = 0
    return Nboot


# Check if data have been segmented
def check_segmented(segmented):
    if not segmented:
        print("You must call segment_data() first.")
    return segmented


# Check whether Welch's power spectrum estimate has been computed
def check_Welch_power(power):
    computed = True
    try:
        if (power is None):
            raise ValueError
    except ValueError:
        print("Error!")
        print("Welch's power spectrum estimate not computed.")
        print("Use Welch_powspec() first.")
        computed = False
    return computed


# Check whether periodogram has been computed
def check_power(power):
    computed = True
    try:
        if (power is None):
            raise ValueError
    except ValueError:
        print("Error!")
        print("Window, Fourier coefficients, and periodogram not computed.")
        print("Use pow_FT() to compute the above.")
        computed = False
    return computed


# Check oversample keyword
def check_oversample(oversample):
     try:
         good_oversample = (((type(oversample) is int) or \
                             (type(oversample) is float)) \
                             and (oversample > 0))
         if not good_oversample:
              raise ValueError
     except ValueError:
         print("Oversample must be number > 0: returning")      
     return good_oversample


# Check for valid Nyquist frequency
def check_Nyquist(Nyquist):
    try:
        valid_Nyquist = (((type(Nyquist) is int) or \
                           type(Nyquist is float)) \
                          and (Nyquist > 0))
        if not valid_Nyquist:
            raise ValueError 
    except ValueError:
        print("Nyquist must be float > 0 - returning")
    return valid_Nyquist


def check_int_segments(seg):
    """check for valid integer number of segments."""

    try:
        valid_seg = (seg >= 2)
        if not valid_seg:
            raise ValueError
    except ValueError:
        print("Number of segments must be >= 2 - no segmenting performed")
        return False
    return True


def check_custom_segments(seg, N):
    """check for valid custom segmentation format."""
    
    try:
        valid_seg = (isinstance(seg, np.ndarray) and (seg.ndim == 2) and \
                    (seg.shape[1] == 2) and (np.issubdtype(seg[0,0], int)) \
                    and (seg[-1,1] <= N))
        if not valid_seg:
            raise TypeError
    except TypeError:
        print("Segment input format not understood. seg must be either integer")
        print("number of segments >=2, or 2-d numpy array of integers, with each row")
        print("giving the beginning and (end point + 1) of a segment,")
        print("e.g. np.array([[0, 84], [65, 110], [93, 170]]).")
        print("End of last segment must be <= length of time series.")
        return False
    return True     


# Check validity of linear or log plot scale keyword
def check_plot_scale(scale):
    valid_y = ((scale == 'log10') or (scale == 'linear'))
    if not valid_y:     
        print("Invalid setting for y-axis scale. Defaulting to log10.")
        scale = 'log10'
    return scale


# Check valid vlines keyword
def check_vlines(vlines):
    valid_vlines = True
    if not isinstance(vlines, list):
        print('vlines keyword must be list')
        valid_vlines = False
    else:
        for vl in vlines:
            valid_vl = isinstance(vl, int) or isinstance(vl, float)
            if not valid_vl:
                print('All entries in vlines list must be int or float')
                valid_vlines = False
    return valid_vlines
    

# Check that coherence has been computed
def check_coherence(coh):
    if coh is None:
        print('No coherence computed. Use Welch_coherence_powspec() first.')
        return False
    else:
        return True


# Check for valid linewidth keyword
def check_linewidth(lw):
    if ((not isinstance(lw, float)) and (not isinstance(lw, int))) \
         or (lw < 0.1):
         print('Invalid linewidth. Defaulting to 0.8.')
         lw = 0.8 
    return lw


# Check for valid tolerance
def check_tol(tol, quiet=False):
    if (not isinstance(tol, float)) or (tol >= 1) or (tol <= 0):
        if not quiet:
            print('Invalid tolerance. Defaulting to 1e-8.')
        tol = 1e-8
    return tol


# Check for valid 2-d objective plot limits (red noise fit)
def check_oplot_limits(oplot_limits, model_type, quiet=False):
    defaults_pl = np.array([[-3, 0], [-3, 3]])
    defaults_ar1 = np.array([[0.001, 1], [0.5, 1.5]])
    if model_type == 'ar1':
        defaults = defaults_ar1
    else:
        defaults = defaults_pl
    if not isinstance(oplot_limits, np.ndarray):
        if not quiet:
            print('oplot_limits must be ndarray. Setting defaults.')
        oplot_limits = defaults
    elif oplot_limits.shape != (2,2):
        if not quiet:
            print('oplot_limits must be ndarray of [[xlow, xhigh], [ylow, yhigh]].')
            print('Setting defaults.')
        oplot_limits = defaults
    else:
        pass
    return oplot_limits


# Check for valid red noise model type (ar1 or power law)
def check_red_noise_type(red_type):
    valid = (red_type == 'ar1') or (red_type == 'powerlaw')
    if not valid:
        print('Invalid red noise model type. Defaulting to ar1.')
        red_type = 'ar1'
    return red_type


# Check for valid model parameter guesses
def check_param_guesses(guesses, quiet=False):
    error_message = 'Parameter guesses not understood. Must be numpy array' \
                    +'\n or list of length 2. Setting defaults.'
    if ((not isinstance(guesses, np.ndarray)) and (not isinstance(guesses, list))):
        if not quiet:
            print(error_message)
        return False
    elif (len(guesses) != 2) or \
         (not isinstance(guesses[0], float) \
          and not isinstance(guesses[0], int)) \
          or (not isinstance(guesses[1], float) \
              and not isinstance(guesses[1], int)):
        if not quiet:
            print(error_message)
        return False
    else:
        return True


def check_start_gridpoint(sg, quiet=False):
    if not (isinstance(sg, int) and (sg >= 0)):
        if not quiet:
            print('Invalid start gridpoint for red noise fit. Defaulting to 1.')
        sg = 1
    return sg