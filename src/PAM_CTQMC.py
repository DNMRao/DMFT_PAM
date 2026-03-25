import shutil
import pyalps.mpi as mpi                # mpi library
from pyalps.hdf5 import h5ar            # hdf5 interface
import pyalps.cthyb as cthyb            # the solver module
from numpy import sqrt,cosh,sinh,exp,pi #some math
from numpy import array,zeros,append
from math import fabs
##################################################################################################################
#                                                                                                                #
#                                               P A R A M E T E R S                                              #
#                                                                                                                #
##################################################################################################################

# This script takes some time to run to get converged results. Make sure the runtime is large enough to get
# sensible results (depends on the number of processes).
runtime_dmft=60       # 2000 runtime for each DMFT iteration
runtime_dmft_final=100 # 20000 increase runtime on final iteration for additional measurements
dmft_iterations=3     # number of DMFT iterations

# perform calculations for fixed U. 
#U      = 2.0
#J      = U*0.00
#x=1.5*U-2.5*J
x=2.0
previous_present=0
# for simplicity, this script is for a single set of parameters only
# we list all solver parameters here for completeness
parms = {
# solver parameters
# general
'SWEEPS'                     : 1000000000,                         #sweeps to be done
'THERMALIZATION'             : 1000,                               #thermalization sweeps to be done
'SEED'                       : 42,                                 #random number seed
'N_MEAS'                     : 1000,                                #number of sweeps after which a measurement is done
'N_ORBITALS'                 : 4,                                  #number of 'orbitals', i.e. number of spin-orbital degrees of freedom or segments
'BASENAME'                   : "hyb.param",                        #base name of the h5 output file
'MAX_TIME'                   : runtime_dmft,                       #runtime of the solver per iteration
'VERBOSE'                    : 1,                                  #whether to output extra information
'COMPUTE_VERTEX'             : 0,                                  #whether to compute the vertex function
'TEXT_OUTPUT'                : 1,                                  #whether to write results in human readable (text) format
# file names
'DELTA'                      : "Delta.h5",                         #file name of the hybridization function
'DELTA_IN_HDF5'              : 1,
'U_MATRIX'                   : "U_matrix.dat",                                   #whether to read the hybridization from an h5 archive
'U\''                        : 0.0,
'J'                          : 0.0,
'MU_VECTOR'                  : "muvector.dat",                #chemical potential (MU=U/2-2K'(0) corresponds to half-filling; here K(0)=Lambda^2/w0)
'BETA'                       : 60.0,                               #inverse temperature
# measurements
'MEASURE_freq'               : 1,                                  #whether to measure single-particle Green's function on Matsubara frequencies
'MEASURE_legendre'           : 0,                                  #whether to measure single-particle Green's function in Legendre polynomial basis
'MEASURE_g2w'                : 0,                                  #whether to measure two-particle Green's function on Matsubara frequencies
'MEASURE_h2w'                : 0,                                  #whether to measure the higher-order correlation function for the vertex on Matsubara frequencies
'MEASURE_nn'                 : 0,                                  #whether to measure equal-time density-density correlations
'MEASURE_nnt'                : 0,                                  #whether to measure the density-density correlation function (local susceptibility) in imaginary time
'MEASURE_nnw'                : 0,                                  #whether to measure the density-density correlation function (local susceptibility) on Matsubara frequencies
'MEASURE_sector_statistics'  : 0,                                  #whether to measure sector statistics
# measurement parameters
'N_HISTOGRAM_ORDERS'         : 100,                                 #maximum order for the perturbation order histogram
'N_TAU'                      : 1500,                               #number of imaginary time points (tau_0=0, tau_N_TAU=BETA)
'N_MATSUBARA'                : 512,   
'N_nn'                       : 100,                               #number of imaginary time points for the density-density correlation function
'N_W'                        : 100,
'N_LEGENDRE'                 : 35,                                 #number of Legendre coefficients
# additional parameters (used outside the solver only)
't'                          : 1.0,
'SPINFLIP'                   : 1,              #hopping
'mix'                         : 0.5                                 #mixing parameter for hybridization update
}# parms

if mpi.rank==0:
   I=complex(0.,1.)
   mu=0.0
   z=[]
   states=[]
   N_fre=5000
   grid_space=0.001
   hopping=1.0
   def DOS(N_points,dw,t):
      for i in range(-N_points,N_points+1):
         z.append(dw*i)           # Generate an enegry grid E.
      for i in range(2*N_points+1):
          states.append((1.0/sqrt(pi))*exp(-z[i]**2))   # If E**2 > 4.0 then avoid it. 

      return z,states    # return the grid and Density of states
   DOS(N_fre,grid_space,hopping)
   FINAL_G=[]
   f_orbit_G=[]
   iw1=[]
   gap=0.5
   N_mastu=parms["N_MATSUBARA"]  #1024
   beta1=parms['BETA']
   if(previous_present==0):
    def Img_Green1(N_mastu,N_points,beta1,dw,v,z,states,mu):
        g1=[]
        g2=[]
        iw1=[]
        hyb1=[]
        hyb2=[]
        for i in range(N_mastu):
          G_omega=complex(0.0,0.0)
          iw1.append(complex(0.0,((2*i+1)*pi)/beta1))
          for j in range(2*N_points+1):
              G_omega=G_omega+((dw*states[j])/(iw1[i]+mu-(v**2/(iw1[i]+mu))-z[j]))
          
          f_orbit_G.append(1.0/((1.0/(iw1[i]+mu))*(1.0+((v**2*G_omega)/(iw1[i]+mu)))))
          FINAL_G.append(1.0/G_omega)
          
          hyb1.append(iw1[i]+mu-FINAL_G[i])
          hyb2.append(iw1[i]+mu-f_orbit_G[i])
        p=len(hyb1)
        for i in range(p):
          g1.append(hyb1[i])
          g2.append(hyb2[i])
        for i in range(parms['N_TAU']+1):
          tau=i*parms['BETA']/parms['N_TAU']
          g0tau=0.0;
          g1tau=0.0;
          for n in range(parms['N_MATSUBARA']):
            iw=complex(0.0,(2*n+1)*pi/parms['BETA'])
            g0tau+=((g1[n]-(((parms['t']**2/2.0)+v**2)/iw))*exp(-iw*tau)).real
            g1tau+=((g2[n]-(((parms['t']**2/2.0)+v**2)/iw))*exp(-iw*tau)).real     
          g0tau *= 2.0/parms['BETA']
          g1tau *= 2.0/parms['BETA']
          g0tau += -((parms['t']**2/2.0)+v**2)/2.0 
          g1tau += -((parms['t']**2/2.0)+v**2)/2.0                                           # add back contribution of the tail
          delta1.append(-fabs(g0tau))                                  # delta=t**2 g
          delta2.append(-fabs(g1tau))
        return delta1,delta2
#    def Img_Green2(N_mastu,N_points,beta1,dw,v,z,states,sigma1,sigma2,mu):
#        g2=[]
#        hyb8=[]
#        for i in range(N_mastu):
#          G_omega=complex(0.0,0.0)
#          iw1.append(complex(0.0,((2*i+1)*pi)/beta1))
#          for j in range(2*N_points+1):
#             G_omega=G_omega+((dw*states[j]*(iw1[i]+mu-sigma1[i]-z[j]))/(((iw1[i]+mu-sigma2[i]+z[j])*(iw1[i]+mu-sigma1[i]-z[j]))-v**2))
#          FINAL_G.append(1.0/G_omega)
#          hyb8.append(iw1[i]+mu-sigma2[i]-FINAL_G[i])
#        p=len(hyb8)
#        for i in range(p):
#          g2.append(hyb8[i])
#        for i in range(parms['N_TAU']+1):
#         tau=i*parms['BETA']/parms['N_TAU']
#         g0tau=0.0;
#         for n in range(parms['N_MATSUBARA']):
#           iw=complex(0.0,(2*n+1)*pi/parms['BETA'])
#           g0tau+=((g2[n]-((parms['t']**2+v**2)/iw))*exp(-iw*tau)).real # Fourier transform with tail subtracted
#         g0tau *= 2.0/parms['BETA']
#         g0tau += -(parms['t']**2+v**2)/2.0 # add back contribution of the tail
#         delta2.append(-fabs(g0tau))
#        return delta2       
    delta1=[]
    delta2=[]
    Img_Green1(N_mastu,N_fre,beta1,grid_space,gap,z,states,mu)
    ar=h5ar(parms['DELTA'],'w')
    for m in range(parms["N_ORBITALS"]):
       if((m==0)or(m==1)):
        ar['/Delta_%i'%m]=delta1
       else:
        ar['/Delta_%i'%m]=delta2
    del ar    



    f=open("muvector.dat","w")
    for m in range(parms["N_ORBITALS"]):
        if((m==0) or (m==1)):
          f.write("%f "%(0.0))
        else:
          f.write("%f "%(x))
    f.close()

   else:
     f=open("muvector.dat","w")
     for m in range(parms["N_ORBITALS"]):
       if((m==0) or (m==1)):
          f.write("%f "%(0))
       else:
        f.write("%f "%(x))
     f.close()

     ar=h5ar(parms['DELTA'],'w')
     for m in range(parms['N_ORBITALS']):
       delta_old=ar['/Delta_%i'%m]
       ar['/Delta_%i'%m]=delta_old
     del ar

mpi.world.barrier() # wait until solver input is written to file

###################################################################################################################
#                                                                                                                 #
#                                D M F T   S E L F C O N S I S T E N C Y    L O O P                               #
#                                                                                                                 #
###################################################################################################################
for it in range(dmft_iterations):

  if mpi.rank==0:
    print "****************************************************************************"
    print "*                           DMFT iteration %3i                             *"%(it)
    print "****************************************************************************"

  # !always make sure that parameters are changed on all threads equally!
  # (i.e. don't wrap this into an 'if mpi.rank==0' statement)
  if it==dmft_iterations-1:
    parms['MAX_TIME'] = runtime_dmft_final
    # turn on additional measurements for the final dmft interation
    parms['MEASURE_nn']=1
    parms['MEASURE_nnt']=1
    parms['TEXT_OUTPUT']=1  # this will write results of the final iteration in text format

  # write parameters for reference (on master only)
  if mpi.rank==0:
    ar=h5ar(parms['BASENAME']+'.h5','a')
    ar['/parameters']=parms
    ar['/parameters%i'%it]=parms # this is a backup for each iteration
    del ar

  # solve the impurity model in parallel
  cthyb.solve(parms)

  # self-consistency on the master
  if mpi.rank==0:
    if(parms['TEXT_OUTPUT']==1):
      shutil.copy("Gt.dat", "Gt%i.dat"%it)
      shutil.copy("Sw.dat", "Sw%i.dat"%it)
      shutil.copy("simulation.dat", "simulation%i.dat"%it) # keep some basic information for each iteration
                                                                               # read Green's function from file
    ar=h5ar(parms['BASENAME']+'.out.h5','rw')
    sigma1=array(zeros(parms['N_MATSUBARA']))
    sigma2=array(zeros(parms['N_MATSUBARA']))
    sigma3=array(zeros(parms['N_MATSUBARA']))
    sigma4=array(zeros(parms['N_MATSUBARA']))

  
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    sigma1=ar['/S_omega/0/mean/value']
    sigma2=ar['/S_omega/1/mean/value']
    sigma3=ar['/S_omega/2/mean/value']
    sigma4=ar['/S_omega/3/mean/value']
    N_points=N_fre
    mu=x
    delta1=[]
    delta2=[]
    g1=[]
    g2=[]
    iw1=[]
    FINAL_G1=[]
    f_orbit_G1=[]
    dw=grid_space
    v=gap
    beta1=parms['BETA']
    hyb1=[]
    hyb2=[]
         
    for i in range(N_mastu):
       G_omega=complex(0.0,0.0)
       iw1.append(complex(0.0,((2*i+1)*pi)/beta1))
       for j in range(2*N_points+1):
           G_omega=G_omega+((dw*states[j])/(iw1[i]+mu-((sigma1[i]+sigma2[i])/2.0)-(v**2/(iw1[i]+mu-((sigma3[i]+sigma4[i])/2.0)))-z[j]))

       f_orbit_G1.append(1.0/((1.0/(iw1[i]+mu-((sigma3[i]+sigma4[i])/2.0)))*(1.0+((v**2*G_omega)/(iw1[i]+mu-((sigma3[i]+sigma4[i])/2.0))))))
       FINAL_G1.append(1.0/G_omega)

       hyb1.append(iw1[i]+mu-FINAL_G1[i])
       hyb2.append(iw1[i]+mu-f_orbit_G1[i])
    p=len(hyb1)
    for i in range(p):
        g1.append(hyb1[i])
        g2.append(hyb2[i])
    for i in range(parms['N_TAU']+1):
          tau=i*parms['BETA']/parms['N_TAU']
          g0tau=0.0;
          g1tau=0.0;
          for n in range(parms['N_MATSUBARA']):
            iw=complex(0.0,(2*n+1)*pi/parms['BETA'])
            g0tau+=((g1[n]-(((parms['t']**2/2.0)+v**2)/iw))*exp(-iw*tau)).real
            g1tau+=((g2[n]-(((parms['t']**2/2.0)+v**2)/iw))*exp(-iw*tau)).real
          g0tau *= 2.0/parms['BETA']
          g1tau *= 2.0/parms['BETA']
          g0tau += -((parms['t']**2/2.0)+v**2)/2.0
          g1tau += -((parms['t']**2/2.0)+v**2)/2.0                                           # add back contribution of the tail
          delta1.append(-fabs(g0tau))                                  # delta=t**2 g
          delta2.append(-fabs(g1tau))
    ar['G_tau_new_0']=delta1
    ar['G_tau_new_1']=delta1
    ar['G_tau_new_2']=delta2
    ar['G_tau_new_3']=delta2
  
    del ar

    ar=h5ar(parms['BASENAME']+'.out.h5','r')
    gt=array(zeros(parms['N_TAU']+1))
    ft=array(zeros(parms['N_TAU']+1))
    for m in range(parms['N_ORBITALS']):
      if((m==0) or (m==1)):
        gt+=ar['G_tau_new_%i'%m]
      else:
        ft+=ar['G_tau_new_%i'%m]
    gt/=2.0
    ft/=2.0
    del ar

    ar=h5ar(parms['DELTA'],'w')
    for m in range(parms['N_ORBITALS']):
        if((m==0)or(m==1)):
          ar['/Green_%i'%m]=gt
        else:
          ar['/Green_%i'%m]=ft
    del ar
    gt=array(zeros(parms['N_TAU']+1))
    ar=h5ar(parms['DELTA'],'rw')
    for m in range(parms['N_ORBITALS']):
      delta_old=ar['/Delta_%i'%m]
      gt=ar['/Green_%i'%m]
      delta_new=array(zeros(parms['N_TAU']+1))
      delta_new=(1.-parms['mix'])* gt + parms['mix']*delta_old # mix old and new delta
      ar['/Delta_%i'%m]=delta_new
    del ar

mpi.world.barrier()






    



#         for i in range(N_mastu):
#           G_omega=complex(0.0,0.0)
#           iw1.append(complex(0.0,((2*i+1)*pi)/beta1))
#           for j in range(2*N_points+1):
#            G_omega=G_omega+((dw*states[j]*(iw1[i]+mu-sigma1[i]+z[j]))/(((iw1[i]+mu-sigma1[i]+z[j])*(iw1[i]+mu-sigma1[i]-z[j]))-v**2))
#           FINAL_G1.append(1.0/G_omega)
#           hyb1.append(iw1[i]+mu-sigma1[i]-FINAL_G1[i])
#         p=len(hyb1)
#         for i in range(p):
#           g1.append(hyb1[i])
#         for i in range(parms['N_TAU']+1):
#          tau=i*parms['BETA']/parms['N_TAU']
#          g0tau=0.0;
#          for n in range(parms['N_MATSUBARA']):
#            iw=complex(0.0,(2*n+1)*pi/parms['BETA'])
#            g0tau+=((g1[n]-((parms['t']**2+gap**2)/iw))*exp(-iw*tau)).real # Fourier transform with tail subtracted
#          g0tau *= 2.0/parms['BETA']
#          g0tau += -(parms['t']**2+gap**2)/2.0 # add back contribution of the tail
#          delta1.append(-fabs(g0tau)) # delta=t**2 g
#         ar['G_tau_new_%i'%m]=delta1
#        elif(m==1):
#           sigma2=ar['/S_omega/%i/mean/value'%m]
#           g2=[]
#           mu=x
#           delta2=[]
#           iw2=[]
#           FINAL_G2=[]
#           N_points=N_fre
#           dw=grid_space
#           v=gap
#           beta1=60.0
#           hyb2=[]
#           for i in range(N_mastu):
#             G_omega=complex(0.0,0.0)
#             iw2.append(complex(0.0,((2*i+1)*pi)/beta1))
#             for j in range(2*N_points+1):
#               G_omega=G_omega+((dw*states[j]*(iw2[i]+mu-sigma2[i]+z[j]))/(((iw2[i]+mu-sigma2[i]+z[j])*(iw2[i]+mu-sigma2[i]-z[j]))-v**2))
#             FINAL_G2.append(1.0/G_omega)
#             hyb2.append(iw1[i]+mu-sigma2[i]-FINAL_G2[i])
#
#           p=len(hyb2)
#           for i in range(p):
#             g2.append(hyb2[i])
#           for i in range(parms['N_TAU']+1):
#             tau=i*parms['BETA']/parms['N_TAU']
#             g0tau=0.0;
#             for n in range(parms['N_MATSUBARA']):
#              iw=complex(0.0,(2*n+1)*pi/parms['BETA'])
#              g0tau+=((g2[n]-((parms['t']**2+gap**2)/iw))*exp(-iw*tau)).real # Fourier transform with tail subtracted
#             g0tau *= 2.0/parms['BETA']
#             g0tau += -(parms['t']**2+gap**2)/2.0 # add back contribution of the tail
#             delta2.append(-fabs(g0tau)) # 
#           ar['G_tau_new_%i'%m]=delta2
#        elif(m==2):
#           sigma3=ar['/S_omega/%i/mean/value'%m]
#           delta3=[]
#           g3=[]
#           mu=x
#           iw3=[]
#           FINAL_G3=[]
#           N_points=N_fre
#           dw=grid_space
#           v=gap
#           beta1=60.0
#           hyb3=[]
#           for i in range(N_mastu):
#             G_omega=complex(0.0,0.0)
#             iw3.append(complex(0.0,((2*i+1)*pi)/beta1))
#             for j in range(2*N_points+1):
#               G_omega=G_omega+((dw*states[j]*(iw3[i]+mu-sigma3[i]-z[j]))/(((iw3[i]+mu-sigma3[i]+z[j])*(iw3[i]+mu-sigma3[i]-z[j]))-v**2))
#             FINAL_G3.append(1.0/G_omega)
#             hyb3.append(iw1[i]+mu-sigma3[i]-FINAL_G3[i])

#           p=len(hyb3)
#           for i in range(p):
#             g3.append(hyb3[i])
#           for i in range(parms['N_TAU']+1):
#             tau=i*parms['BETA']/parms['N_TAU']
#             g0tau=0.0;
#             for n in range(parms['N_MATSUBARA']):
#              iw=complex(0.0,(2*n+1)*pi/parms['BETA'])
#              g0tau+=((g3[n]-((parms['t']**2+gap**2)/iw))*exp(-iw*tau)).real # Fourier transform with tail subtracted
#             g0tau *= 2.0/parms['BETA']
#             g0tau += -(parms['t']**2+gap**2)/2.0 # add back contribution of the tail
#             delta3.append(-fabs(g0tau)) # 
#           ar['G_tau_new_%i'%m]=delta3
#        else:
#           sigma4=ar['/S_omega/%i/mean/value'%m]
#           delta4=[]
#           g4=[]
#           mu=x
#           iw4=[]
#           FINAL_G4=[]
#           N_points=N_fre
#           dw=grid_space
#           v=gap
#           beta1=60.0
#           hyb4=[]
#           for i in range(N_mastu):
#             G_omega=complex(0.0,0.0)
#             iw4.append(complex(0.0,((2*i+1)*pi)/beta1))
#             for j in range(2*N_points+1):
#               G_omega=G_omega+((dw*states[j]*(iw4[i]+mu-sigma4[i]-z[j]))/(((iw4[i]+mu-sigma4[i]+z[j])*(iw4[i]+mu-sigma4[i]-z[j]))-v**2))
#             FINAL_G4.append(1.0/G_omega)
#             hyb4.append(iw1[i]+mu-sigma4[i]-FINAL_G4[i])
#           p=len(hyb4)
#           for i in range(p):
#             g4.append(hyb4[i])
#           for i in range(parms['N_TAU']+1):
#             tau=i*parms['BETA']/parms['N_TAU']
#             g0tau=0.0;
#             for n in range(parms['N_MATSUBARA']):
#              iw=complex(0.0,(2*n+1)*pi/parms['BETA'])
#              g0tau+=((g4[n]-((parms['t']**2+gap**2)/iw))*exp(-iw*tau)).real # Fourier transform with tail subtracted
#             g0tau *= 2.0/parms['BETA']
#             g0tau += -(parms['t']**2+gap**2)/2.0 # add back contribution of the tail
#             delta4.append(-fabs(g0tau)) # 
#           ar['G_tau_new_%i'%m]=delta4

#    del ar

#    ar=h5ar(parms['BASENAME']+'.out.h5','r')      
#    ar=h5ar(parms['DELTA'],'r')   
#    gt=array(zeros(parms['N_TAU']+1))
#    ft=array(zeros(parms['N_TAU']+1))
#    for m in range(parms['N_ORBITALS']):
#      if((m==0) or (m==1)):
#        gt+=ar['G_tau_new_%i'%m]
#         for i in range(parms['N_TAU']+1):
#            gt.append((Gre1[i]+Gre2[i])/2.0)
#      else:
#         for i in range(parms['N_TAU']+1):
#            ft.append((Gre3[i]+Gre4[i])/2.0)
#        ft+=ar['G_tau_new_%i'%m]
#      sum+=ar['simulation/results/density_%i/mean/value'%m]
#    occu=sum/2.0
#    gt/=2.0
#    ar['/Green_%i'%m]=gt
#    ft/=2.0
#    del ar
    
#    kt=[]
#    lt=[]
#    mt=[]
#    nt=[]
#    ar=h5ar(parms['DELTA'],'w')
#    ar=h5ar(parms['DELTA'],'w')
#    for m in range(parms['N_ORBITALS']):
#        if((m==0)or(m==1)):
#          for i in range(parms['N_TAU']+1):
#              kt.append(gt[i])
#          ar['/Green_%i'%m]=gt
#        elif(m==1):
#          for i in range(parms['N_TAU']+1):
#              lt.append(gt[i])
#          ar['/Green_%i'%m]=lt
#        elif(m==2):
#          for i in range(parms['N_TAU']+1):
#              mt.append(gt[i])
#          ar['/Green_%i'%m]=mt
#
#        else:
#           for i in range(parms['N_TAU']+1):
#              nt.append(gt[i])
#           ar['/Green_%i'%m]=ft
#    del ar
#    gt=array(zeros(parms['N_TAU']+1))
#    ar=h5ar(parms['DELTA'],'rw')
#    for m in range(parms['N_ORBITALS']):
#      delta_old=ar['/Delta_%i'%m]
#      gt=ar['/Green_%i'%m]
#      delta_new=array(zeros(parms['N_TAU']+1))
#      delta_new=(1.-parms['mix'])* gt + parms['mix']*delta_old # mix old and new delta
#      ar['/Delta_%i'%m]=delta_new
#    del ar

#mpi.world.barrier()
# go back and loop

