import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from scipy.optimize import minimize
from copy import deepcopy
from TimeSeries import TimeSeries
from input_checks import *

plt.rcParams.update({"font.size":16, "axes.labelsize":16, 
                     "font.family":"sans-serif", "font.sans-serif":"Arial"})

ar1_param_guesses = np.array([0.7, 1])
pl_param_guesses = np.array([-1.2, 0.1])
"""default model parameter guesses."""


# Workhorse functions to generate spectrum models and time-domain noise realizations

def ar1spec(frequency, phi, sigma):
    """calculate AR(1) power spectrum from model parameters."""
    
    return (sigma**2) / (1 - 2*phi*np.cos(2*np.pi*frequency) + phi**2)
    

def plspec(frequency, exponent, logcoeff):
    """calculate power law spectrum from model parameters."""
    
    return np.exp(exponent * np.log(frequency) + logcoeff)
    

def gen_ar1(time, phi, sigma):
    """generate a time-domain ar1 realization from model parameters."""

    dt = np.diff(time)
    N = len(time)
    zeta = sigma * np.random.randn(N)
    ar1real = np.zeros(N)
    ar1real[0] = zeta[0]
    for i in range(N-1):
        ar1real[i+1] = phi**dt[i] * ar1real[i] + zeta[i]
    return ar1real


def gen_pl(time, expt, logcoeff, fgrid):
    """generate a time-domain realization from a power law spectrum."""
    
    N = len(time)
    k = len(fgrid)
    Delta_f = fgrid[1] - fgrid[0]
    specmodel = plspec(fgrid, expt, logcoeff)
    randphases = 2*np.pi * np.random.random(k)
    plreal = np.zeros(N)
    for i in range(N):
        plreal[i] = np.sum(np.sqrt(specmodel * 2*np.pi*Delta_f) * \
           np.cos(2*np.pi * fgrid * time[i] + randphases))
    return plreal
    

# Objective functions

def wnll_ar1(params, frequency, specest):
    """compute Whittle negative log likelihood for AR(1) model."""

    specmod = ar1spec(frequency, params[0], params[1])
    return sum((np.log(specmod) + (specest/specmod)))


def wnll_pl(params, frequency, specest):
    """compute Whittle negative log likelihood for power law model."""

    specmod = plspec(frequency, params[0], params[1])
    return sum((np.log(specmod) + (specest/specmod)))


def norm_ps(fft_inp, freq, specest, start_ind, Welch=False):
    """normalize power spectrum estimate on FAL frequency grid.

    Args:
        fft_inp (ndarray): nfft calculation input data after detrending and windowing.
        freq (ndarray): grid of non-negative frequencies in nfft calculation.
        specest (ndarray): power spectrum estimate to be normalized.
        start_ind (int): index of lowest frequency to be included in FAL calculations.
        Welch (bool): if True, spectrum estimate used Welch's method, else periodogram.

    Returns:
        ndarray: power spectrum estimate normalized for FAL frequency grid.  
    """
    df = freq[1] - freq[0] # Frequency grid spacing
    if Welch:
        yy = np.concatenate(fft_inp).ravel().real
    else:
        yy = fft_inp.real
    frange = freq[-1] - freq[start_ind]
    ynorm = np.var(yy) / (np.sum(df * specest[start_ind:]) / frange)
    return specest * ynorm    
    

# Class begins here

class RedNoise:
    """methods for calculating red noise-based false alarm levels."""

    def __init__(self, tsinp, err, Welch=False, red_noise_type='ar1', 
                 method='Nelder-Mead', tol=1e-8, start_gridpoint=1, 
                 oplot_limits=np.array([[0.001, 1], [0.5, 1.5]]),
                 quiet=False):
        """set time series, power spectrum estimate, and fit parameters for red noise FALS.

        If RedNoise functions are called from NWelch, this RedNoise object is created
        automatically, and the data and most of the fitting parameters will be pegged 
        to NWelch class variables. If the RedNoise module is used standalone, you 
        will need to instantiate the RedNoise object yourself and use the keywords to 
        set fitting parameters. Defaults are provided.

        Args:
            tsinp (ndarray): input TimeSeries object.
            err (ndarray): array containing observation error bars.

        Kwargs:
            Welch (bool): if True, fit red noise model to Welch's power spectrum estimate.
            red_noise_type (str): type of model to fit; options are 'ar1' or 'powerlaw'.
            method (str): Whittle NLL minimization method used by scipy.optimize.minimize.
            tol (float): tolerance for fit convergence.
            start_gridpoint (int): lowest gridpoint index for fit; set >=1 to exclude f=0.
            oplot_limits (ndarray): axis limits for pseudocolor plot of NLL(param1, param2).
            quiet (bool): if False, print out parameter error messages.

        Attributes:
            ts (TimeSeries): TimeSeries object with standardized observations.
            err (ndarray): array containing observation error bars.
            Welch (bool): whether power spectrum was computed with Welch's method.
            red_noise_type (str): type of red noise model to fit.
            method (str): Whittle NLL minimization method used by scipy.optimize.minimize.
            tol (float): tolerance for fit convergence.
            start_gridpoint (int): lowest gridpoint index for fit.
            oplot_limits (ndarray): axis limits for pseudocolor plot of NLL(param1, param2).
            fgrid (ndarray): frequency grid for noise model calculations.
            specest (ndarray): estimated power spectrum.
            trend (bool): whether or not to detrend time series.
            trend_type (str): type of time series detrending, 'linear' or 'quadratic'.
            combine_mode (str): how to combine segment spectra for Welch's, 'median' or 'mean'.

        Raises:
            ValueError: if tsinp.t and err don't have the same lengths.
        """
        
        try:
            if not array_check(tsinp.t, err, domain='time'):
                raise ValueError
        except ValueError:
            return

        self.err = err / np.std(tsinp.obs) # Standardize error bars
        Welch = check_Bool(Welch, False)
        if Welch:
            if not check_Welch_power(tsinp.Welch_pow):
                return
        else:
            if not check_power(tsinp.power):
                return
        self.Welch = Welch
                
        self.red_noise_type = check_red_noise_type(red_noise_type)
        self.method = minimize_method_check(method, quiet=quiet)
        self.tol = check_tol(tol, quiet=quiet)
        self.oplot_limits = check_oplot_limits(oplot_limits, self.red_noise_type, quiet=quiet)
        self.start_gridpoint = check_start_gridpoint(start_gridpoint, quiet=quiet)

        # TimeSeries object that will be used for the red noise analysis
        ts = deepcopy(tsinp)

        # Observations are standardized to have variance 1
        ts.obs = (ts.obs - np.mean(ts.obs)) / np.std(tsinp.obs)

        # To get the correct normalization, the power spectrum estimate must be
        #  computed on the frequency grid that the FALs will use, [start_gridpoint:]
        # The problem is the power law. With the AR(1), you can use zero frequency
        #  in the grid and not have normalization problems.

        if self.Welch:
            self.trend = tsinp.Welch_trend
            self.trend_type = tsinp.Welch_trend_type
            self.combine_mode = tsinp.mode
            ts.Welch_powspec(trend=self.trend, trend_type=self.trend_type, 
                             mode=self.combine_mode)
            pspec = ts.get_Welch()
            self.fgrid = pspec['frequency']
            self.specest = norm_ps(ts.Welch_fft_input_data, self.fgrid, pspec['Welch_power'], 
                                   self.start_gridpoint, Welch=True)
          
        else:
            self.trend = tsinp.trend
            self.trend_type = tsinp.trend_type
            ts.pow_FT(window=tsinp.window, trend=self.trend, trend_type=self.trend_type, 
                      N_bootstrap=0, quiet=True)
            pgram = ts.get_periodogram()
            self.fgrid = pgram['frequency']
            self.specest = norm_ps(ts.fft_input_data, self.fgrid, pgram['periodogram'],
                                   self.start_gridpoint, Welch=False)

        self.ts = ts
        # Done
    

    def model_fit(self, guess_pars, red_noise_type=None, plot_fit=True, 
                  plot_objective=True, print_result=True, quiet=False):
        """Find best-fit parameters for red noise model.
    
        Args:
            guess_pars (ndarray/list): initial guesses for parameters.
    
        Kwargs:
            red_noise_type (str/None): type of red noise model to fit, ar1 or powerlaw.
            plot_fit (bool): if True, display estimated spectrum with best-fit model.
            plot_objective (bool): if True, display objective function plots from fitting.
            print_result (bool): if True, print best-fit parameters and convergence info.
            quiet (bool): if False, print warnings about input parameters.
    
        Returns:
            ndarray: best-fit model parameters.
            float: Whittle NLL of best-fit model.
        """
    
        # Keyword checks
        plot_fit = check_Bool(plot_fit, True)
        plot_objective = check_Bool(plot_objective, True)
        print_result = check_Bool(print_result, True)
        if red_noise_type is None:
            red_noise_type = self.red_noise_type
        else:
            red_noise_type = check_red_noise_type(red_noise_type)
        if not check_param_guesses(guess_pars, quiet=quiet):
            if red_noise_type == 'ar1':
                guess_pars = ar1_param_guesses
            else:
                guess_pars = pl_param_guesses
    
        # Define minimization bounds
        bnds_ar1 = ((-1, 1), (0, None))
        bnds_pl = ((-7, 3), (None, None))
    
        if red_noise_type == 'ar1':
            wnll = wnll_ar1
            bounds = bnds_ar1
            specmod = ar1spec
        else:
            wnll = wnll_pl
            bounds = bnds_pl
            specmod = plspec

        fr = self.fgrid[self.start_gridpoint:]
        sp = self.specest[self.start_gridpoint:]
    
        #Callback function to store Whittle NLLs of each minimize iteration
        objective_values = []
        def keep_NLL(x):
            objective_values.append(wnll(x, fr, sp))
    
        # Minimization             
        estspec_wnll = minimize(wnll, guess_pars, args=(fr, sp),
                                method=self.method, tol=self.tol, 
                                bounds=bounds, callback=keep_NLL)
    
        # Printing results
        if print_result:
            if red_noise_type == 'ar1':
                print("----------- AR(1) FITTING RESULTS ----------")
                print("Phi = %0.3f"%(estspec_wnll.x[0]))
                print("Sigma = %0.3f"%(estspec_wnll.x[1]))
            else:
                print("----------- Power law FITTING RESULTS ----------")
                print("Exponent = %0.3f"%(estspec_wnll.x[0]))
                print("Natural log of coefficient = %0.3f"%(estspec_wnll.x[1]))
            print("Whittle NLL = %0.3f"%(estspec_wnll.fun))

        if red_noise_type == 'ar1':
            loglog=False
        else:
            loglog=True
            
        # Plot best-fit model
        if plot_fit:
            self.plot_bestfit(estspec_wnll.x, red_noise_type=red_noise_type, loglog=loglog)
    
        # Plot objective function diagnostics
        if plot_objective:
            self.plot_objective(objective_values, self.oplot_limits, red_noise_type=red_noise_type)
    
        return estspec_wnll.x, estspec_wnll.fun, specmod(fr, *estspec_wnll.x)


    def plot_bestfit(self, model_pars, red_noise_type=None, loglog=False):
        """Plot estimated power spectrum with best-fit model.
    
        Args:
            model_pars (ndarray): parameters of best-fit model.
    
        Kwargs:
            red_noise_type (str/None): name of red noise model, ar1 or powerlaw.
            loglog (bool): if True, make a loglog plot, otherwise it will be semilog-y.
        """
        if red_noise_type is None:
            red_noise_type = self.red_noise_type
        else:
            red_noise_type = check_red_noise_type(red_noise_type)
        loglog = check_Bool(loglog, False)
        sg = self.start_gridpoint
    
        plt.figure(figsize=(10,6))
        if loglog:
            plt.loglog(self.fgrid[sg:], self.specest[sg:], label=r"$\hat{S}(f)$", 
                       color="green", alpha=0.6)
        else:
            plt.semilogy(self.fgrid[sg:], self.specest[sg:], label=r"$\hat{S}(f)$",
                         color="green", alpha=0.6)
        if red_noise_type == 'ar1':
            plt.plot(self.fgrid[sg:], ar1spec(self.fgrid[sg:], *model_pars), 
                     color="purple", label="AR(1) fit")
        else:
            plt.plot(self.fgrid[sg:], plspec(self.fgrid[sg:], *model_pars), 
                     color='purple', label='Power-law fit')
        plt.grid(color='0.85')
        plt.xlabel('Frequency')
        plt.ylabel('Power spectral density')
        plt.legend(loc='lower left', fontsize='small', ncol=2,
                   facecolor='white', framealpha=1)


    # Use this function to reset the objective function plot limits
    def set_oplot_limits(self, oplot_limits, quiet=False):
        """Reset objective function plot limits."""
        
        self.oplot_limits = check_oplot_limits(oplot_limits, self.red_noise_type, 
                                               quiet=quiet)

    
    # Plot objective function and minimization check
    def plot_objective(self, objective_values, oplot_limits, red_noise_type):
        """Diagnostic plots of fit results.
        
        Four panels: objective function vs. number ofiterations,
        pseudocolor plot of objective function as a function of parameter guesses,
        line plots of objective function marginalized over each parameter.
    
        Args:
            objective_values (list): Whittle NLL values at each iteration returned by model_fit.
            oplot_limits (ndarray): axis boundaries for objective function plots.
            red_noise_type (str/None): type of red noise model. If set, 'ar1' or 'powerlaw'
        """

        if red_noise_type is None:
            red_noise_type = self.red_noise_type
        else:
            red_noise_type = check_red_noise_type(red_noise_type)
            
        x = np.linspace(oplot_limits[0][0], oplot_limits[0][1], 100)
        y = np.linspace(oplot_limits[1][0], oplot_limits[1][1], 100)
        X, Y = np.meshgrid(x, y)
        sg = self.start_gridpoint

        if red_noise_type == 'ar1':
            wnll = wnll_ar1
        else:
            wnll = wnll_pl
    
        ofunc = np.zeros((len(x),len(y)))
        for i in range(len(x)):
            for j in range(len(y)):
                pars = np.array([X[i,j], Y[i,j]]) 
                ofunc[i,j] = wnll(pars, self.fgrid[sg:], self.specest[sg:])
    
        min_idx = np.unravel_index(np.argmin(ofunc), ofunc.shape)
        min_x = X[min_idx]
        min_y = Y[min_idx]
    
        #1D objective function and parameters
        param2 = min_y
        obj_func1 = np.zeros(len(x))
        for i in range(len(x)):
            obj_func1[i]= wnll([x[i], param2], self.fgrid[sg:], self.specest[sg:])
    
        param1 = min_x
        obj_func2 = np.zeros(len(y))
        for i in range(len(y)):
            obj_func2[i]= wnll([param1, y[i]], self.fgrid[sg:], self.specest[sg:])
    
        #Plotting the 4 plots together
    
        if red_noise_type=='ar1':
            xlabel = r"$\phi$"
            ylabel = r"$\sigma$"
        else:
            xlabel = 'Exponent'
            ylabel = 'Coefficient'
        whitnllstr = 'Whittle NLL'
    
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10,7))
        fig.suptitle("Minimization check with objective function plots")
        plt.subplots_adjust(left=0.1, right=0.9, bottom=0.1, top=0.9, 
                            wspace=0.4, hspace=0.4)
    
        # Plot 1: Objective function vs. iterations
        ax1.plot(objective_values)
        ax1.set_xlabel("Number of iterations")
        ax1.set_ylabel(whitnllstr)
        ax1.grid(color='0.85')
    
        # Plot 2: 2D objective function vs. parameters
        logrange = np.log10(np.max(ofunc) - np.min(ofunc))
        #levels = np.logspace(np.log10(np.min(ofunc)),           
        #                      np.log10(np.max(ofunc)), 20)
        levels = np.logspace(0, logrange, 20) + np.min(ofunc)
        norm = colors.BoundaryNorm(boundaries=levels, ncolors=256)
        ax2.pcolormesh(X, Y, ofunc, norm = norm)
        c0 = ax2.scatter(min_x, min_y, color='red', marker='o', s=10)
        fig.colorbar(c0, ax=ax2)
        ax2.set_xlabel(xlabel)
        ax2.set_ylabel(ylabel)
    
        # Plot 3: Objective function vs. parameter 1
        ax3.plot(x, obj_func1)
        ax3.scatter(x[np.argmin(obj_func1)], np.min(obj_func1), color="black")
        ax3.set_xlabel(xlabel)
        ax3.set_ylabel(whitnllstr)
        ax3.grid(color='0.85')
    
        # Plot 4: Objective function vs. parameter 2
        ax4.plot(y,obj_func2)
        ax4.scatter(y[np.argmin(obj_func2)], np.min(obj_func2), color="black")
        ax4.set_xlabel(ylabel)
        ax4.set_ylabel(whitnllstr)
        ax4.grid(color='0.85')


    def choose_noise_model(self, plot=True, print_result=True, oplot_limits_ar1=None,
                           oplot_limits_pl=None):
        """Automatically determine most appropriate noise model.
    
        For automatic noise model selection, we will
        simply fit both models and pick the one with the lower
        Whittle NLL. Result is stored in self.red_noise_type.
        We won't compute NLL distributions here.       
        Use nll_distributions() to generate full distributions 
        and visually examine them.
    
        Kwargs:
            plot (bool): if True, plot the best-fit models and objective functions.
            print_result (bool): if True, print fitting results.
            oplot_limits_ar1 (bool): objective function plots for AR(1) model.
            oplot-limits_pl (bool): objective function plots for power law model.
        """
    
        plot = check_Bool(plot, True)
        print_result = check_Bool(print_result, True)
        oplot_limits_ar1 = check_oplot_limits(oplot_limits_ar1, 'ar1', quiet=True)
        oplot_limits_pl = check_oplot_limits(oplot_limits_pl, 'powerlaw', quiet=True)

        self.set_oplot_limits(oplot_limits_ar1)
        ar1_pars, ar1_nll, ar1_estspec = \
                self.model_fit(ar1_param_guesses, plot_fit=plot, plot_objective=plot,
                               red_noise_type='ar1', print_result=print_result, quiet=True)

        self.set_oplot_limits(oplot_limits_pl)
        pl_pars, pl_nll, pl_estspec = \
                self.model_fit(pl_param_guesses, plot_fit=plot, plot_objective=plot,
                               red_noise_type='powerlaw', print_result=print_result, quiet=True)

        if ar1_nll <= pl_nll:
            self.red_noise_type = 'ar1'
        else:
            self.red_noise_type = 'powerlaw'
    
        if print_result:
            print('Best-fit model: ' + self.red_noise_type)


    def FALs(self, num_spec_fits=1000, num_spec_models=1000, 
             red_noise_type=None, combine_mode='mean', 
             guess_pars=ar1_param_guesses, plot_distribution=True, 
             plot_FALs=True, return_WNLLs=False, return_pars=False):
        """compute FALs using Monte Carlo realizations of the time series. 

        Minimum number of Monte Carlo data realizations is 1 (Olafsdottir method).
        Minimum number of time-domain model realizations 100.
        For best results, set num_spec_models >= 1000 to get 1% false alarm levels. 
        Set num >= 10000 to get 0.1% false alarm levels. You must have at least
        num iterations to get a (1/num) false alarm level.
    
        Kwargs:
            num_spec_fits (int): number of spectrum model fits to Monte Carlo data realizations.
            num_spec_models (int): number of time-domain model realizations for FAL calculation.
            red_noise_type (str/None): name of red noise model type, ar1 or powerlaw.
            combine_mode (str): method to combine Welch's spectrum estimates, 'median' or 'mean'.
            guess_pars (ndarray): guess parameters for model fitting.
            plot_distribution (bool): if True, plot the resulting NLL distribution.
            plot_FALs (bool): if True, plot power spectrum estimate with FALs.
            return_WNLLs (bool): if True, return Whittle NLLs
            return_pars (bool): if True, return fitted params.

        Returns:
            dict: dictionary of frequency-dependent 5%, 1% and (if computed) 0.1% FALs.
                Optionally, also return Monte Carlo Whittle NLLs and best-fit parameters.

        Raises:
            ValueError: if num < 100.
        """
    
        # Input checks
        if (num_spec_models < 100):
            print('Must set num_spec_models >= 100 to run Monte Carlo')
            return

        if (not isinstance(num_spec_fits, int) or (num_spec_fits < 1)):
            print('Not a valid number of model spectrum fits. Defaulting to 200.')
            num_spec_fits=200

        if red_noise_type is None:
            red_noise_type = self.red_noise_type
        else:
            red_noise_type = check_red_noise_type(red_noise_type)
    
        if not check_param_guesses(guess_pars):
            if red_noise_type == 'ar1':
                guess_pars = ar1_param_guesses
            else:
                guess_pars = pl_param_guesses

        sg = self.start_gridpoint
        N = self.ts.N
        Nf = len(self.fgrid)
        specmodels = np.zeros((num_spec_models, Nf-sg))
        bfpars = np.zeros((num_spec_fits, 2))
        wnlls = np.zeros(num_spec_fits)

        # Save power spectrum of actual observations
        spec_orig = self.specest

        # Now perform the Monte Carlo
        for i in range(num_spec_fits):
            # TimeSeries object for Monte Carlo loop
            tsMC = deepcopy(self.ts)
            # Fit spectrum models to Monte Carlo realization of observations
            tsMC.obs = self.ts.obs + np.random.randn(N) * self.err
            # Same type of power spectrum estimate for MC realization as for data
            if self.Welch:
                tsMC.Welch_powspec(trend=self.trend, trend_type=self.trend_type, 
                                   mode=self.combine_mode)
                tsMC_rslt = tsMC.get_Welch()
                self.specest = norm_ps(tsMC.Welch_fft_input_data, tsMC_rslt['frequency'], 
                                       tsMC_rslt['Welch_power'], sg, Welch=True)
            else:
                tsMC.pow_FT(trend=self.trend, trend_type=self.trend_type, N_bootstrap=0, 
                            quiet=True)
                tsMC_rslt = tsMC.get_periodogram()
                self.specest = norm_ps(tsMC.fft_input_data, tsMC_rslt['frequency'], 
                                       tsMC_rslt['periodogram'], sg, Welch=False)
            # Fit the model power spectrum to the Monte Carlo realization
            pars, wnll, _ = self.model_fit(guess_pars, plot_fit=False, 
                                           red_noise_type=red_noise_type,
                                           plot_objective=False, print_result=False)
            wnlls[i] = wnll
            bfpars[i, :] = pars
            if i % 100 == 0:
                print(i, 'fitting iterations finished')
            # Done with model fits to data realizations

        # Now get time-domain realizations and spectra of fitted models
        inds = np.random.choice(num_spec_fits, num_spec_models)
        for i in range(num_spec_models):
            if red_noise_type == 'ar1':
                tdrealiz = gen_ar1(self.ts.t, *bfpars[inds[i], :])
            else:
                tdrealiz = gen_pl(self.ts.t, *bfpars[inds[i], :], self.fgrid[sg:])
            # Make sure the mean is 0
            tdrealiz -= np.mean(tdrealiz)
            # Now estimate its power spectrum in the same way as was done for the data
            tsmod = deepcopy(self.ts)
            tsmod.obs = tdrealiz.astype(complex)
            if self.Welch:
                # No detrending for model time series, as models reflect power spectra
                #  of already detrended time series
                tsmod.Welch_powspec(trend=self.trend, trend_type=self.trend_type, 
                                    mode=self.combine_mode)
                tsmod_rslt = tsmod.get_Welch()
                speciter = norm_ps(tsmod.Welch_fft_input_data, tsmod_rslt['frequency'], 
                                   tsmod_rslt['Welch_power'], sg, Welch=True)
            else:
                tsmod.pow_FT(trend=self.trend, trend_type=self.trend_type, N_bootstrap=0, 
                             quiet=True)
                tsmod_rslt = tsmod.get_periodogram()
                speciter = norm_ps(tsmod.fft_input_data, tsmod_rslt['frequency'], 
                                   tsmod_rslt['periodogram'], sg, Welch=False)
            specmodels[i,:] = speciter[sg:]
            # Print loop progress
            if i % 100 == 0:
                print(i, 'FAL iterations finished')
            # Finished with Monte Carlo

        # Make self.estspec belong to the observations again, not the Monte Carlo iteration
        self.specest = spec_orig
    
        # Plot the NLL distribution
        if plot_distribution:
            if red_noise_type == 'ar1':
                titlestr = 'AR(1)'
            else:
                titlestr = 'Power law'
            plt.hist(wnlls, color='mediumseagreen', alpha=0.7)
            plt.xlabel('Whittle NLL')
            plt.ylabel('Number of trials')
            plt.title(titlestr + ' model')
            plt.grid(color='0.85')

        # Calculate FALs
        fal5 = np.quantile(specmodels, 0.95, axis=0)
        fal1 = np.quantile(specmodels, 0.99, axis=0)
        fal_dict = {'fal_freq':self.fgrid[sg:], 'norm_spec':self.specest[sg:], 
                    'fal5pct':fal5, 'fal1pct':fal1}
        if num_spec_models >= 1000:
            fal01 = np.quantile(specmodels, 0.999, axis=0)
            fal_dict['fal0.1pct'] = fal01
        if num_spec_models >= N:
            fal1oN = np.quantile(specmodels, 1-1/N, axis=0)
            fal_dict['fal1oN'] = fal1oN

        if plot_FALs:
            plt.figure(figsize=(9,5))
            plt.semilogy(self.fgrid[sg:], self.specest[sg:])
            if num_spec_models >= N:
                plt.plot(self.fgrid[sg:], fal1oN, label='1/N')
            if num_spec_models >= 1000:
                plt.plot(self.fgrid[sg:], fal01, label='0.1%')
            plt.plot(self.fgrid[sg:], fal1, label='1%')
            plt.plot(self.fgrid[sg:], fal5, label='5%')
            plt.grid(color='0.85')
            plt.legend(title='FALs', loc='center left', bbox_to_anchor=(1, 0.5))
            plt.xlabel('Frequency')
            plt.ylabel(r"$\hat{S}(f)$")

        if return_WNLLs:
            fal_dict['Monte Carlo NLLs'] = wnlls

        if return_pars:
            fal_dict['Monte Carlo pars'] = bfpars
    
        return fal_dict