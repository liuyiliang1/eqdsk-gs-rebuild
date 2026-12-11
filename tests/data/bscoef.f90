program bscoef
! Coefficient-only oracle for gsforge/bootstrap.py.
! Copies the Sauter block of models/mod_bootstrap_functions.f90 (subroutine
! bootstrap_current, JOREK model600) verbatim, with no JOREK modules, so the
! Python transcription can be checked term by term against the Fortran.
  implicit none
  integer :: i, j
  real*8 :: ft, nue, ZZ, X, L31v, L34v, F32_ee, F32_ei, L32v, alpha0, alpha
  real*8 :: ft_grid(5), nue_grid(6)

  data ft_grid  /0.05d0, 0.20d0, 0.50d0, 0.75d0, 0.95d0/
  data nue_grid /1.0d-3, 1.0d-2, 1.0d-1, 1.0d0, 1.0d1, 1.0d2/

  ZZ = 1.d0

  do i = 1, 5
    ft = ft_grid(i)
    do j = 1, 6
      nue = nue_grid(j)

      ! --- L31
      X   = ft / ( 1. + (1.-0.1*ft)*sqrt(Nue) + 0.5*(1.-ft)*Nue/ZZ )
      L31v = (1. + 1.4/(ZZ+1.))*X - 1.9/(ZZ+1.)*X**2 + 0.3/(ZZ+1.)*X**3 + 0.2/(ZZ+1.)*X**4

      ! --- L34
      X   = ft / ( 1. + (1.-0.1*ft)*sqrt(Nue) + 0.5*(1.-0.5*ft)*Nue/ZZ )
      L34v = (1. + 1.4/(ZZ+1.))*X - 1.9/(ZZ+1.)*X**2 + 0.3/(ZZ+1.)*X**3 + 0.2/(ZZ+1.)*X**4

      ! --- L32 (electron + ion pieces)
      X      = ft / ( 1. + 0.26*(1.-ft)*sqrt(Nue) + 0.18*(1.-0.37*ft)*Nue/sqrt(ZZ) )
      F32_ee = (0.05+0.62*ZZ)/(ZZ*(1.+0.44*ZZ))*(X-X**4) + 1./(1.+0.22*ZZ)*(X**2 - X**4 - 1.2*(X**3 - X**4)) + 1.2/(1.+0.5*ZZ)*X**4
      X      = ft / ( 1. + (1.+0.6*ft)*sqrt(Nue) + 0.85*(1.-0.37*ft)*Nue*(1.+ZZ) )
      F32_ei = -(0.56+1.93*ZZ)/(ZZ*(1.+0.44*ZZ))*(X-X**4) + 4.95/(1.+2.48*ZZ)*(X**2 - X**4 - 0.55*(X**3 - X**4)) - 1.2/(1.+0.5*ZZ)*X**4
      L32v   = F32_ee + F32_ei

      ! --- alpha (Nui replaced by Nue: the shape is the same)
      alpha0 = -1.17*(1.-ft) / (1. - 0.22*ft - 0.19*ft**2)
      alpha  = ( (alpha0 + 0.25*(1.-ft**2)*sqrt(Nue)) / (1.0+0.5*sqrt(Nue)) + 0.315*Nue**2*ft**6 ) / (1.0 + 0.15*Nue**2*ft**6)

      write(*,'(6es24.15)') ft, nue, L31v, L34v, L32v, alpha
    end do
  end do

end program bscoef
