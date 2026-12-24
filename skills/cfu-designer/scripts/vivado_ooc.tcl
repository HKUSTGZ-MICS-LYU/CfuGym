# Fixed, non-project Vivado out-of-context CFU flow. Inputs are DATA only.
# argv: private files.txt, fresh output directory, MHz, threads, approved part.
if {$argc != 5} { error "Expected files, output, MHz, threads, part" }
lassign $argv files_manifest out frequency threads part
set out [file normalize $out]
if {![regexp {^xc[a-z0-9]+-[a-z0-9-]+$} $part]} { error "Invalid FPGA part token" }
if {[llength [get_parts -quiet $part]] != 1} { error "Unknown/unsupported FPGA part" }
if {![string is double -strict $frequency] || $frequency <= 0 || $frequency > 1000} {
    error "Invalid frequency"
}
if {![string is integer -strict $threads] || $threads < 1 || $threads > 64} {
    error "Invalid thread count"
}
set metrics [open [file join $out metrics.tsv] {WRONLY CREAT EXCL}]
fconfigure $metrics -encoding utf-8 -translation lf
proc metric {key value} {
    global metrics
    puts $metrics "$key\t[string map [list \t { } \r { } \n { }] $value]"
    flush $metrics
}
proc one_port {name} {
    set ports [get_ports -quiet $name]
    if {[llength $ports] != 1} { error "Required port is absent/ambiguous: $name" }
    return $ports
}
proc internal_timing {mode delay} {
    set regs [all_registers -cells]
    if {[llength $regs] == 0} {
        metric cfu.internal.$mode.exists 0
        return
    }
    set paths [get_timing_paths -delay_type $delay -from $regs -to $regs \
                   -max_paths 1 -nworst 1 -sort_by slack -no_report_unconstrained]
    metric cfu.internal.$mode.exists [expr {[llength $paths] != 0}]
    if {[llength $paths] == 0} { return }
    set failing [get_timing_paths -delay_type $delay -from $regs -to $regs \
                     -max_paths 10000 -nworst 1 -slack_lesser_than 0 \
                     -no_report_unconstrained]
    if {[llength $failing] >= 10000} { error "Negative path metrics truncated" }
    set worst_by_endpoint [dict create]
    foreach negative $failing {
        set endpoint [get_property ENDPOINT_PIN $negative]
        set slack [get_property SLACK $negative]
        if {![dict exists $worst_by_endpoint $endpoint] || $slack < [dict get $worst_by_endpoint $endpoint]} {
            dict set worst_by_endpoint $endpoint $slack
        }
    }
    set total 0.0
    dict for {endpoint slack} $worst_by_endpoint { set total [expr {$total + $slack}] }
    metric cfu.internal.$mode.total_negative_slack_ns $total
    metric cfu.internal.$mode.failing_endpoints [dict size $worst_by_endpoint]
    set path [lindex $paths 0]
    foreach {property suffix} {SLACK slack_ns DATAPATH_DELAY datapath_delay_ns \
                              STARTPOINT_PIN startpoint ENDPOINT_PIN endpoint} {
        metric cfu.internal.$mode.${suffix} [get_property $property $path]
    }
}
metric vivado.version [version -short]
metric part $part
metric target_frequency_mhz $frequency
metric phase inputs
set result [catch {
    set_param general.maxThreads $threads
    set f [open $files_manifest r]
    fconfigure $f -encoding utf-8
    set files [split [string trimright [read $f] \n] \n]
    close $f
    if {[llength $files] == 0} { error "Empty hardware fileset" }
    set root [file normalize [file join $out inputs]]
    set dirs [list $root]
    foreach path $files {
        set normalized [file normalize $path]
        if {[string first "${root}/" $normalized] != 0 || ![file isfile $normalized]} {
            error "File outside private input root: $path"
        }
        lappend dirs [file dirname $normalized]
    }
    set dirs [lsort -unique $dirs]
    cd $root
    foreach path $files {
        switch -- [string tolower [file extension $path]] {
            .v - .sv { read_verilog -sv $path }
            default { error "Unsupported input file" }
        }
    }
    set_property include_dirs $dirs [current_fileset]
    set xdc [file join $out constraints.xdc]
    set f [open $xdc {WRONLY CREAT EXCL}]
    fconfigure $f -encoding utf-8 -translation lf
    puts $f [format {create_clock -name cfu_clk -period %.9f [get_ports clk]
set_false_path -from [get_ports reset]
set_property IOSTANDARD LVCMOS33 [get_ports]} [expr {1000.0 / $frequency}]]
    close $f
    read_xdc $xdc
    synth_design -mode out_of_context -top AgentCfu -part $part -flatten_hierarchy none
    metric phase post_synth
    report_utilization -file [file join $out utilization_synth.rpt]
    opt_design
    metric phase post_opt
    place_design
    metric phase post_place
    route_design
    metric phase post_route
    report_utilization -file [file join $out utilization.rpt]
    report_timing_summary -delay_type min_max -max_paths 20 -report_unconstrained \
        -file [file join $out timing_summary.rpt]
    report_route_status -file [file join $out route_status.rpt]
    foreach {key property} {fully_routed ROUTED_FULLY errors_in_routes ERRORS_IN_ROUTES fully_placed PLACED_FULLY} {
        metric route.$key [report_route_status -boolean_check $property]
    }
    report_drc -name ooc_drc -file [file join $out drc.rpt]
    foreach {key severity} {errors Error critical_warnings {Critical Warning} warnings Warning} {
        set count 0
        foreach violation [get_drc_violations -quiet -name ooc_drc] {
            set actual [get_property SEVERITY $violation]
            if {$actual eq $severity} { incr count }
        }
        metric drc.$key $count
    }
    internal_timing setup max
    internal_timing hold min
} message options]
if {$result} {
    metric flow.error $message
    set f [open [file join $out tcl_error.rpt] {WRONLY CREAT EXCL}]
    fconfigure $f -encoding utf-8 -translation lf
    puts $f [dict get $options -errorinfo]
    close $f
}
close $metrics
exit [expr {$result ? 1 : 0}]
