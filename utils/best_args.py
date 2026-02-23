best_args = {
    'fl_digits': {

        'fedavg': {
                'local_lr': 0.01,
                'local_batch_size': 64,
        },
        'fedprox': {
                'local_lr': 0.01,
                'local_batch_size': 64,
                'mu': 0.01,
        },

        'moon': {
                'local_lr': 0.01,
                'local_batch_size': 64,
                'temperature': 0.5,
                'mu':5
        },

        'fpl': {
            'local_lr': 0.01,
            'local_batch_size': 64,
            'Note': '+ MSE'
        }
    },
    'fl_officecaltech': {

        'fedavg': {
            'local_lr': 0.01,
            'local_batch_size': 64,
        },
        'fedprox': {
            'local_lr': 0.01,
            'mu': 0.01,
            'local_batch_size': 64,
        },
        'moon': {
            'local_lr': 0.01,
            'local_batch_size': 64,
            'temperature': 0.5,
            'mu': 5
        },

        'fpl': {
            'local_lr': 0.01,
            'local_batch_size': 64,
            'Note': '+ MSE'
        }
    },
    'fl_vessel': {

        'fedavg': {
            'local_lr': 1e-4,
            'local_train_bs': 4,
            'local_test_bs': 256,
        },
        'fedrefe': {
            'local_lr': 1e-4,
            'local_train_bs': 4,
            'local_test_bs': 256,
        },
        'fedprox': {
            'local_lr': 1e-4,
            'mu': 0.01,
            'local_train_bs': 4,
            'local_test_bs': 64,
        },
        'moon': {
            'local_lr': 1e-4,
            'local_train_bs': 4,
            'local_test_bs': 64,
            'temperature': 0.5,
            'mu': 5
        },
        'fpl': {
            'local_lr': 0.01,
            'local_train_bs': 4,
            'local_test_bs': 64,
            'Note': '+ MSE'
        },
        'fedper': {
            'local_lr': 1e-4,
            'local_train_bs': 4,
            'local_test_bs': 64,
            'mu': 0.01
        },
        'fedkd': {
            'local_lr': 1e-4,
            'local_train_bs': 4,
            'local_test_bs': 64,
        },
        'fedkdmo': {
            'local_lr': 1e-4,
            'local_train_bs': 4,
            'local_test_bs': 64,
        },
        'fedjesus': {
            'local_lr': 1e-4,
            'local_train_bs': 4,
            'local_test_bs': 64,
        },
        'fedvac': {
            'local_lr': 1e-4,
            'local_train_bs': 4,
            'local_test_bs': 64,
        },
        'fedkdpro': {
            'local_lr': 1e-4,
            'mu': 0.01,
            'local_train_bs': 4,
            'local_test_bs': 64,
        },
        'feddyn': {
            'local_lr': 1e-4,
            'reg_lamb': 1e-3,
            'local_train_bs':4,
            'local_test_bs': 64,
        },
        'fedproc': {
            'local_lr': 1e-4,
            'local_train_bs': 4,
            'local_test_bs': 64,
        },
        'fedproto': {
            'local_lr': 1e-4,
            'local_train_bs': 4,
            'local_test_bs': 64,
            'mu': 1
        },
        'fedopt': {
            'local_lr': 1e-4,
            'global_lr': 5e-3,
            'local_train_bs': 4,
            'local_test_bs': 64,
        },
    }
    # 'fl_vessel': {

    #     'fedavg': {
    #         'local_lr': 1e-5,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #     },
    #     'fedprox': {
    #         'local_lr': 1e-5,
    #         'mu': 0.01,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #     },
    #     'moon': {
    #         'local_lr': 1e-5,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #         'temperature': 0.5,
    #         'mu': 5
    #     },
    #     'fpl': {
    #         'local_lr': 0.01,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #         'Note': '+ MSE'
    #     },
    #     'fedper': {
    #         'local_lr': 1e-5,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #         'mu': 0.01
    #     },
    #     'fedkd': {
    #         'local_lr': 1e-5,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #     },
    #     'fedkdmo': {
    #         'local_lr': 1e-5,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #     },
    #     'fedjesus': {
    #         'local_lr': 1e-5,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #     },
    #     'fedowee': {
    #         'local_lr': 1e-5,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #     },
    #     'fedkdpro': {
    #         'local_lr': 1e-5,
    #         'mu': 0.01,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #     },
    #     'fedsp': {
    #         'local_lr': 1e-5,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #     },
    #     'feddyn': {
    #         'local_lr': 1e-5,
    #         'reg_lamb': 1e-3,
    #         'local_train_bs':4,

    #     'local_test_bs': 64,    
    #         },
    #     'fedproc': {
    #         'local_lr': 1e-5,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #     },
    #     'fedproto': {
    #         'local_lr': 1e-5,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #         'mu': 1
    #     },
    #     'fedopt': {
    #         'local_lr': 1e-5,
    #         'global_lr': 5e-3,
    #         'local_train_bs': 4,
    #         'local_test_bs': 64,
    #     },
    # }
}
