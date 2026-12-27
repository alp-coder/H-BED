/* Optional accelerator for Python reference simulate_year (identical 1h logic).
 * Build with build_native.py; test native against the Python reference before use.
 * No external libraries other than libc/libm. */
#include <math.h>
#include <stddef.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#define MN(a,b) fmin((a),(b))
#define MX(a,b) fmax((a),(b))
API void dispatch_year(const double *data, int n, const double *x,
    double elz,double sec,double aux,double eta_c,double eta_d,double soc_min,
    double soc_max,double c_rate,double min_elz,double min_dg,int allow_grid,
    double grid_limit,double loss,double tank_start,double batt_start,int record,double compression,int island_capable,
    double *totals,double *trace,double *end) {
    double tank_cap=x[0],prod_day=x[1],pv_size=x[2],wind_size=x[3],batt_size=x[4],dg_size=x[5];
    double tank=tank_start,batt=batt_start,bmin=batt_size*soc_min,bmax=batt_size*soc_max,
        brate=batt_size*c_rate,produced_today=0.;
    for (int i=0;i<33;i++) totals[i]=0.;
    totals[27]=totals[28]=tank; totals[29]=totals[30]=batt;
    double production_sec=sec+compression;
    for (int t=0;t<n;t++) {
        if(t%24==0) produced_today=0.;
        const double *d=data+5*t;
        double demand=d[0],pv_potential=d[1]*pv_size,wind=d[2]*wind_size,price=d[3];
        double grid_available=allow_grid?d[4]:0.,gmax=grid_limit*grid_available;
        double pv=pv_potential;
        if(allow_grid && !island_capable) pv*=grid_available;
        double pv_blocked=pv_potential-pv,ren=pv+wind;
        double bdismax=MN(brate,MX(0.,(batt-bmin)*eta_d));
        double e_available=ren+bdismax+gmax+dg_size,m0=tank,b0=batt;
        double base_serve=MN(tank,demand);
        if(aux>0.)base_serve=MN(base_serve,e_available/aux);
        double left=MX(0.,e_available-base_serve*aux),extra=MX(0.,demand-base_serve);
        double p_energy=(left<=extra*(production_sec+aux))?left/(production_sec+aux):(left-extra*aux)/production_sec;
        double target=MX(MX(prod_day/24.,extra),MX(0.,(0.5*tank_cap-tank)/6.));
        double room=MX(0.,tank_cap-tank+base_serve+extra);
        double p=MN(MN(MN(MN(target,room),elz/sec),MX(0.,prod_day-produced_today)),MX(0.,p_energy));
        if(p*sec+1e-9<elz*min_elz || p<1e-12)p=0.;
        double serve=MN(demand,tank+p);
        if(aux>0.)serve=MN(serve,MX(0.,(e_available-p*production_sec)/aux));
        double e_elz=p*sec,e_comp=p*compression,e_aux=serve*aux,load=e_elz+e_comp+e_aux;
        tank=tank+p-serve;produced_today+=p;
        double ren_direct=MN(ren,load),residual=MX(0.,load-ren_direct);
        double bd=MN(residual,bdismax);residual=MX(0.,residual-bd);
        double grid=MN(gmax,residual);residual=MX(0.,residual-grid);
        double dg=0.,dump=0.;
        if(residual>1e-9){dg=MN(dg_size,MX(residual,min_dg*dg_size));dump=MX(0.,dg-residual);}
        batt-=bd/eta_d;
        double surplus=MX(0.,ren-ren_direct),charge=0.;
        if(bd<=1e-10){charge=MN(MN(surplus,brate),MX(0.,(bmax-batt)/eta_c));batt+=eta_c*charge;}
        double curtail=surplus-charge,grid_import=grid/(1.-loss),gl=grid_import-grid,unmet=MX(0.,demand-serve);
        double acerr=ren+grid+dg+bd-load-charge-curtail-dump;
        double berr=batt-b0-eta_c*charge+bd/eta_d,merr=tank-m0-p+serve;
        totals[0]+=demand;totals[1]+=pv;totals[2]+=wind;totals[3]+=grid;totals[4]+=grid_import;totals[5]+=gl;
        totals[6]+=dg;totals[7]+=dump;totals[8]+=e_elz;totals[9]+=e_aux;totals[10]+=charge;
        totals[11]+=bd;totals[12]+=curtail;totals[13]+=p;totals[14]+=serve;totals[15]+=unmet;
        if(unmet>1e-6)totals[16]+=1.;
        totals[17]+=grid_import*price;totals[18]=MX(totals[18],grid);
        if(dg>1e-9)totals[19]+=1.;
        totals[20]=MX(totals[20],fabs(acerr));totals[21]=MX(totals[21],fabs(berr));totals[22]=MX(totals[22],fabs(merr));
        totals[23]=MX(totals[23],e_elz);totals[24]=MX(totals[24],dg);totals[25]=MX(totals[25],charge);totals[26]=MX(totals[26],bd);
        totals[27]=MN(totals[27],tank);totals[28]=MX(totals[28],tank);totals[29]=MN(totals[29],batt);totals[30]=MX(totals[30],batt);
        totals[31]+=e_comp;totals[32]+=pv_blocked;
        if(record){
            double *h=trace+28*t;
            h[0]=demand;h[1]=pv;h[2]=wind;h[3]=grid_available;h[4]=price;h[5]=grid;h[6]=grid_import;h[7]=gl;
            h[8]=dg;h[9]=dump;h[10]=e_elz;h[11]=e_aux;h[12]=charge;h[13]=bd;h[14]=curtail;h[15]=p;
            h[16]=serve;h[17]=unmet;h[18]=m0;h[19]=tank;h[20]=b0;h[21]=batt;h[22]=acerr;h[23]=berr;h[24]=merr;h[25]=e_comp;h[26]=pv_blocked;h[27]=pv_potential;
        }
    }
    end[0]=tank;end[1]=batt;
}
